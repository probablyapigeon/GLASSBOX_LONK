import unittest
from types import SimpleNamespace

from lonk_route_word_shadow import RouteWordShadow


class ShadowTest(unittest.TestCase):
    def test_suggestion_leaves_actual_move_intact(self):
        def lonk(name):
            return SimpleNamespace(name=name, semantic_id=name, territory="start",
                                   alive=True, relationships={})

        jarvis, plink = lonk("Jarvis"), lonk("Plink")
        rooms = {name: {"dropped": []} for name in ("start", "left", "right", "end")}
        for destination in ("left", "end"):
            rooms[destination]["dropped"].append({"value": 1})

        def move(agent, room, reason, target):
            agent.territory = room
            return True

        civilization = SimpleNamespace(
            rooms=rooms, edges={"start": ["left", "right"], "right": ["end"]},
            price=lambda item: item["value"], living=lambda: [jarvis, plink], move=move,
        )
        world = SimpleNamespace(civilization=civilization, tick=0)
        events = []

        def emit(event, listener, **details):
            events.append((event, listener, details))

        shadow = RouteWordShadow(world, emit)
        shadow.attach()
        for _ in range(12):
            world.tick += 1
            shadow.hear(plink, jarvis, "route-word dax")
            self.assertTrue(civilization.move(jarvis, "left"))
            jarvis.territory = "start"

        shadow.hear(plink, "Player", "route-word dax")
        self.assertTrue(civilization.move(plink, "right"))
        self.assertEqual(plink.territory, "right")
        self.assertEqual(len(events), 13)
        self.assertTrue(all(event == "route_word_demonstration" for event, _, _ in events[:-1]))
        event, listener, details = events[-1]
        self.assertEqual(event, "route_word_shadow")
        self.assertIs(listener, plink)
        self.assertEqual(details["examples"], 12)
        self.assertEqual(details["suggested_exit"], "left")
        self.assertEqual(details["actual_exit"], "right")
        self.assertAlmostEqual(sum(details["exit_probabilities"].values()), 1.0)


if __name__ == "__main__":
    unittest.main()
