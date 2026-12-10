from app.errors import BusinessError, Conflict, Missing
from app.inventory import change_number, ingest, rows_at_head, snapshot_digest
from app.jsoncodec import MAX_RECORDS, dump, integer, load
from app.policies import get
from app.postings import build


def active(db):
    row = db.execute("SELECT releases.* FROM releases JOIN live USING(generation)").fetchone()
    return dict(row) if row else None


def require_generation(db, expected):
    integer(expected, "expected_generation")
    current = active(db)
    observed = current["generation"] if current else 0
    if observed != expected:
        raise Conflict("Publication changed", details={"generation": observed})
    return current


def get_release(db, generation):
    integer(generation, "generation", 1)
    row = db.execute("SELECT * FROM releases WHERE generation=?", (generation,)).fetchone()
    if row is None:
        raise Missing("Release does not exist")
    return dict(row)


def all_releases(db):
    return [dict(row) for row in db.execute("SELECT * FROM releases ORDER BY generation DESC LIMIT 100")]


def materialized(db, generation):
    return [(row["document_id"], row["sequence"], load(row["body"])) for row in db.execute(
        "SELECT * FROM release_documents WHERE generation=? ORDER BY document_id", (generation,))]


def checked_snapshot(db, release):
    rows = materialized(db, release["generation"])
    if snapshot_digest(rows) != release["checksum"]:
        raise Conflict("Published snapshot does not match its checksum")
    return rows


def _write_release(db, revision, previous, actor, reason, records):
    signature = snapshot_digest(records)
    high_water = change_number(db)
    if previous and reason == "publish" and all(
        previous[key] == value for key, value in
        (("checksum", signature), ("revision", revision), ("high_water", high_water))
    ):
        return previous
    generation = db.execute(
        "INSERT INTO releases(revision,parent,high_water,checksum,reason,actor) VALUES (?,?,?,?,?,?)",
        (revision, previous["generation"] if previous else None, high_water, signature, reason, actor)
    ).lastrowid
    db.executemany("INSERT INTO release_documents VALUES (?,?,?,?)",
                   [(generation, key, sequence, dump(body)) for key, sequence, body in records])
    build(db, generation, previous["generation"] if previous else None, records)
    db.execute("INSERT INTO live VALUES (1,?) ON CONFLICT(singleton) DO UPDATE SET generation=excluded.generation",
               (generation,))
    return get_release(db, generation)


def publish(db, revision, expected, actor, reason="publish"):
    previous = require_generation(db, expected)
    get(db, revision)
    return _write_release(db, revision, previous, actor, reason, rows_at_head(db))


def rollback(db, revision, expected, actor, target):
    previous = require_generation(db, expected)
    if previous is None:
        raise BusinessError("No publication to roll back")
    get(db, revision)
    template = checked_snapshot(db, get_release(db, target))
    target_ids = {key for key, _, _ in template}
    head = {key: (sequence, body) for key, sequence, body in rows_at_head(db)}
    # The target release fixes the catalog member range. Current values, ACLs and withdrawals
    # still win inside it, so a member only survives while it is still present at the head.
    members = {key for key in target_ids if key in head}
    catalog = {key for key in members if head[key][1].get("kind") != "hold"}
    kept, cancelled, settled, removed, events = [], [], [], [], []
    for key, (sequence, body) in sorted(head.items()):
        if body.get("kind") == "hold":
            held = body.get("state") == "held"
            serviceable = body.get("frame") in catalog and body.get("lens") in catalog
            if held and serviceable:
                kept.append(_hold_receipt(key, body, "kept"))
            elif held:
                updated = dict(body, state="cancelled", cancelled_by="rollback",
                               released_frame_units=1, released_lens_units=2)
                events.append({"id": key, "sequence": sequence + 1, "record": updated})
                cancelled.append(_hold_receipt(
                    key, updated, "cancelled",
                    missing=[field for field in ("frame", "lens") if body.get(field) not in catalog]))
            else:
                settled.append(_hold_receipt(key, body, "settled"))
        elif key not in target_ids:
            # A document the target release never knew cannot stay in the restored input;
            # otherwise the live range and the draft disagree for every later operation.
            events.append({"id": key, "sequence": sequence + 1, "withdrawn": True})
            removed.append(key)
    for start in range(0, len(events), MAX_RECORDS):
        ingest(db, events[start:start + MAX_RECORDS])
    # Holds are operational state as well as documents: every hold left at the head stays in
    # the release snapshot, or a kept reservation would silently fall out of search.
    records = rows_at_head(db)
    release = _write_release(db, revision, previous, actor, "rollback", records)
    return {**release,
            "target_generation": target,
            "effective_generation": release["generation"],
            "catalog": {"generation": release["generation"], "revision": revision,
                        "checksum": release["checksum"],
                        "members": sorted(catalog), "member_count": len(catalog),
                        "removed": sorted(removed)},
            "holds": {"kept": kept, "cancelled": cancelled, "settled": settled,
                      "kept_count": len(kept), "cancelled_count": len(cancelled),
                      "settled_count": len(settled)}}


def _hold_receipt(key, body, disposition, **extra):
    # A kept order still occupies the original frame and its two blanks; only a cancelled
    # order returns one frame and two blanks, and only once. The lists stay flat so a receipt
    # for thousands of orders is still cheap to store and replay.
    receipt = {"hold": key, "frame": body.get("frame"), "lens": body.get("lens")}
    if disposition == "cancelled":
        receipt["released_units"] = {"frame": 1, "lens": 2}
        receipt["refund_cents"] = body.get("cost_cents")
    return {**receipt, **extra}
