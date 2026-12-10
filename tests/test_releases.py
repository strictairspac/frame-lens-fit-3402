import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from app import releases
from app.domain.contracts import BASE_QUERY, RECORDS
from app.domain.engine import reserved_units
from app.errors import Conflict
from app.inventory import ingest
from app.policies import stage
from app.postings import lookup
from tests.support import CatalogCase, EDITOR, VIEWER, nonempty_example


class ReleaseTests(CatalogCase):
    def snapshot(self, generation):
        with self.catalog.store.transaction() as db:
            return {key: (sequence, body) for key, sequence, body in releases.checked_snapshot(
                db, releases.get_release(db, generation))}

    def test_ingested_draft_does_not_change_published_search(self):
        generation = self.seed()
        query, _ = nonempty_example()
        active = self.catalog.search(EDITOR, query)
        self.edit("ingest", {"events": [{"id": RECORDS[0]["id"], "sequence": 2, "withdrawn": True}]}, "withdraw")
        unchanged = self.catalog.search(EDITOR, query)
        self.assertEqual(unchanged["generation"], generation)
        self.assertEqual(unchanged, active)

    def test_publish_compare_and_swap_and_noop_generation(self):
        generation = self.seed()
        with self.assertRaises(Conflict):
            self.edit("publish", {"expected_generation": 0, "revision": 1}, "stale")
        same = self.edit("publish", {"expected_generation": generation, "revision": 1}, "no-change")
        self.assertEqual(same["generation"], generation)

    def test_rollback_preserves_current_withdrawals_and_record_values(self):
        initial = self.seed()
        key = RECORDS[0]["id"]
        second = RECORDS[1]
        events = [{"id": key, "sequence": 2, "withdrawn": True},
                  {"id": second["id"], "sequence": 2, "record": second}]
        with self.catalog.store.transaction(write=True) as db:
            ingest(db, events)
            updated = releases.publish(db, 1, initial, "test")
        rollback = self.edit("rollback", {"expected_generation": updated["generation"], "target_generation": initial}, "restore")
        self.assertIn(key, self.snapshot(initial))
        self.assertNotIn(key, self.snapshot(rollback["generation"]))
        self.assertEqual(self.snapshot(rollback["generation"])[second["id"]], (2, second))
        self.assertEqual(rollback["reason"], "rollback")

    def test_rollback_keeps_serviceable_holds_that_were_opened_after_the_target(self):
        initial = self.seed()
        self.hold("H-A", "FRAME-42:LENS-65")
        held = self.hold("H-B", "FRAME-42:LENS-65")
        rollback = self.edit("rollback", {"expected_generation": held["generation"],
                                          "target_generation": initial}, "rollback")
        self.assertEqual(rollback["holds"]["kept_count"], 2)
        self.assertEqual(rollback["holds"]["cancelled_count"], 0)
        self.assertEqual(rollback["catalog"]["generation"], rollback["generation"])
        # Both kept orders still occupy one frame and two blanks each.
        self.assertEqual(self.units(rollback["generation"]),
                         {"FRAME-42": 2, "LENS-65": 0})

    def test_rollback_cancels_dropped_holds_once_and_returns_the_units(self):
        initial = self.seed()
        new_frame = dict(RECORDS[0], id="FRAME-99", title="新架 46", qty=1)
        with self.catalog.store.transaction(write=True) as db:
            ingest(db, [{"id": "FRAME-99", "sequence": 1, "record": new_frame}])
            releases.publish(db, 1, initial, "publisher")
        held = self.hold("H-NEW", "FRAME-99:LENS-65")
        rollback = self.edit("rollback", {"expected_generation": held["generation"],
                                          "target_generation": initial}, "rollback")
        self.assertEqual(rollback["catalog"]["removed"], ["FRAME-99"])
        self.assertEqual([item["hold"] for item in rollback["holds"]["cancelled"]], ["H-NEW"])
        self.assertEqual(rollback["holds"]["cancelled"][0]["missing"], ["frame"])
        self.assertEqual(rollback["holds"]["cancelled"][0]["released_units"], {"frame": 1, "lens": 2})
        self.assertEqual(rollback["holds"]["cancelled"][0]["refund_cents"], 35000)
        # The order is retired once, the new frame is gone, and the blanks are back on the shelf.
        self.assertEqual(self.units(rollback["generation"]), {"FRAME-42": 4, "LENS-65": 4})
        self.assertEqual(self.available(rollback["generation"]), ["FRAME-42:LENS-65", "FRAME-42:LENS-70"])
        self.assertEqual(self.stored_state("H-NEW"), ("cancelled", 2))
        # A retry key replays the identical receipt without releasing anything again.
        replay = self.edit("rollback", {"expected_generation": held["generation"],
                                        "target_generation": initial}, "rollback")
        self.assertEqual(replay, rollback)
        self.assertEqual(self.catalog.status()["generation"], rollback["generation"])
        with self.assertRaises(Conflict):
            self.edit("rollback", {"expected_generation": held["generation"],
                                   "target_generation": initial}, "rollback-fresh-key")

    def test_rollback_leaves_the_live_input_equal_to_the_target_scope(self):
        initial = self.seed()
        record = dict(RECORDS[1], price=21000)
        with self.catalog.store.transaction(write=True) as db:
            ingest(db, [{"id": record["id"], "sequence": 2, "record": record}])
            releases.publish(db, 1, initial, "publisher")
        held = self.hold("H-1", "FRAME-42:LENS-65")
        rollback = self.edit("rollback", {"expected_generation": held["generation"],
                                          "target_generation": initial}, "rollback")
        self.assertEqual(set(rollback["catalog"]["members"]),
                         {row["id"] for row in RECORDS if row["kind"] != "hold"})
        self.assertEqual(rollback["catalog"]["removed"], [])
        self.assertEqual(self.stored_state(record["id"]), (record, 2))
        # A business operation runs immediately on the restored generation, no conflict.
        self.assertEqual(self.units(rollback["generation"]), {"FRAME-42": 3, "LENS-65": 2})
        result = self.edit("operate", {"command": "cancel_hold", "expected_generation": rollback["generation"],
                                       "payload": {"hold": "H-1"}}, "cancel-after-rollback")
        self.assertEqual(result["response"]["released_lens_units"], 2)
        self.assertEqual(self.units(result["generation"]), {"FRAME-42": 4, "LENS-65": 4})

    def test_six_thousand_holds_settle_within_two_seconds(self):
        initial = self.seed()
        for start in range(0, 6000, 2000):
            batch = [self.hold_event(f"H-{number:04d}") for number in range(start, start + 2000)]
            self.edit("ingest", {"events": batch}, f"holds-{start}")
        with self.catalog.store.transaction(write=True) as db:
            current = releases.publish(db, 1, initial, "publisher")["generation"]
        started = time.perf_counter()
        rollback = self.edit("rollback", {"expected_generation": current,
                                          "target_generation": initial}, "bulk")
        self.assertLess(time.perf_counter() - started, 2.0)
        self.assertEqual(rollback["holds"]["kept_count"], 6000)
        self.assertEqual(rollback["holds"]["cancelled_count"], 0)
        self.assertEqual(rollback["holds"]["settled_count"], 0)
        self.assertIn("catalog", rollback)

    def test_two_cabinets_rolling_back_at_once_settle_once_and_query_within_two_seconds(self):
        initial = self.seed()
        batch = []
        for number in range(6000):
            # North and south orders use the same frame, so both cabinets write to one release.
            batch.append(self.hold_event(f"H-{number:04d}", store="north" if number % 2 else "south"))
        for start in range(0, 6000, 2000):
            self.edit("ingest", {"events": batch[start:start + 2000]}, f"holds-{start}")
        with self.catalog.store.transaction(write=True) as db:
            current = releases.publish(db, 1, initial, "publisher")["generation"]
        started = time.perf_counter()
        gate = Barrier(2)

        def cabinet(name):
            gate.wait(timeout=5)
            # A disconnected client retries with a fresh key against the re-read release.
            for attempt in range(3):
                expected = current if attempt == 0 else self.catalog.status()["generation"]
                try:
                    return self.edit("rollback", {"expected_generation": expected,
                                                  "target_generation": initial}, f"{name}-{attempt}")
                except Conflict:
                    continue
            raise AssertionError("cabinet never settled")

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(cabinet, ("north", "south")))
        # Both cabinets end on one restored catalog and the six thousand orders are reserved
        # exactly once; a second settle over the same head cannot double-count.
        live = self.catalog.status()["generation"]
        self.assertEqual(self.reserved(live), {"FRAME-42": 6000, "LENS-65": 12000})
        self.assertEqual({result["catalog"]["checksum"] for result in results},
                         {results[0]["catalog"]["checksum"]})
        self.assertEqual([result["holds"]["kept_count"] for result in results], [6000, 6000])
        self.assertEqual([result["holds"]["settled_count"] for result in results], [0, 0])
        # A live query issued inside the same two-second window already reads the new release.
        result = self.catalog.search(VIEWER, BASE_QUERY)
        self.assertEqual(result["generation"], live)
        self.assertLess(time.perf_counter() - started, 2.0)

    def hold_event(self, key, store="north"):
        return {"id": key, "sequence": 1, "record": {
            "id": key, "kind": "hold", "owner": VIEWER.name, "state": "held", "store": store,
            "frame": "FRAME-42", "lens": "LENS-65", "cost_cents": 35000,
            "frame_count_revision": 8, "lens_count_revision": 8}}

    def hold(self, key, basket):
        payload = {"hold": key, "basket": basket, "query": BASE_QUERY,
                   "frame_count_revision": 8, "lens_count_revision": 8}
        return self.edit("operate", {"command": "hold_fit", "payload": payload,
                                     "expected_generation": self.catalog.status()["generation"]},
                         f"hold-{key}", VIEWER)

    def reserved(self, generation):
        with self.catalog.store.transaction() as db:
            current = releases.active(db)
            self.assertEqual(current["generation"], generation)
            rows = [body for _, _, body in releases.checked_snapshot(db, current)]
        reservation = reserved_units(rows)
        return {key: reservation[key] for key in ("FRAME-42", "LENS-65")}

    def units(self, generation):
        with self.catalog.store.transaction() as db:
            current = releases.active(db)
            self.assertEqual(current["generation"], generation)
            rows = [body for _, _, body in releases.checked_snapshot(db, current)]
        reserved = reserved_units(rows)
        shelves = {row["id"]: row["qty"] - reserved[row["id"]] for row in rows if "qty" in row}
        return {key: shelves[key] for key in ("FRAME-42", "FRAME-99", "LENS-65") if key in shelves}

    def available(self, generation):
        result = self.catalog.search(VIEWER, BASE_QUERY)
        self.assertEqual(result["generation"], generation)
        return [item["id"] for item in result["items"]]

    def stored_state(self, key):
        with self.catalog.store.transaction() as db:
            row = db.execute("SELECT body,sequence FROM documents WHERE id=?", (key,)).fetchone()
            return json.loads(row["body"]).get("state", json.loads(row["body"])), row["sequence"]

    def test_publication_checksum_detects_storage_divergence(self):
        generation = self.seed()
        with self.catalog.store.transaction(write=True) as db:
            db.execute("UPDATE release_documents SET sequence=sequence+1 WHERE generation=?", (generation,))
        with self.assertRaisesRegex(Conflict, "checksum"):
            self.snapshot(generation)

    def test_republication_indexes_the_mutated_document_only_for_new_release(self):
        ids = ["one", "two"]
        with self.catalog.store.transaction(write=True) as db:
            revision = stage(db, {}, "test")["revision"]
            ingest(db, [{"id": key, "sequence": 1, "record": {"title": "shared " + key}} for key in ids])
            first = releases.publish(db, revision, 0, "test")["generation"]
            ingest(db, [{"id": "one", "sequence": 2, "record": {"title": "unique"}}])
            second = releases.publish(db, revision, first, "test")["generation"]
            self.assertEqual(lookup(db, first, "shared"), ids)
            self.assertEqual(lookup(db, second, "shared"), ["two"])
            self.assertEqual(lookup(db, second, "unique"), ["one"])
