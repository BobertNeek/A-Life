"""Reader tests only. No test record is sent to a creature."""
from copy import deepcopy
import unittest

from analyze_environment_choices import contrast, goal, lesson, persistence, response
from analyze_environment_learning import summarize
from test_environment_learning import example


def arrival(phase="retained"):
    first = dict(example(), phase=phase)
    second = deepcopy(first)
    second["before"] = deepcopy(first["after"])
    second["after"]["learner"]["body"]["temperature_stress"] = .1
    second["decision"]["actions"] = []
    return [first, second]


def response_for(rows):
    return response(rows[0]["phase"], 0, rows, summarize(rows))


def panel():
    rows = arrival()
    data = summarize(rows)
    samples = {}
    for focus in (0, 1):
        for exposure in ("early", "delayed"):
            info = response_for(rows)
            info["correct"] = exposure == "early"
            samples[focus, exposure] = dict(index=len(samples), openings={"retained": data["opening"]},
                                            lesson=dict(visited_both=True, directly_relieved=True,
                                                        peer_at_warm_site=False),
                                            exact=True, responses={"retained": info})
    return samples


class ChoiceTests(unittest.TestCase):
    def test_direction(self):
        for phase in ("reversed", "heat_swap"):
            self.assertEqual(goal(phase, 0), "toy")
            self.assertEqual(goal(phase, 1), "nest")
        for phase in ("immediate", "retained", "appearance", "moved", "extinguished"):
            self.assertEqual(goal(phase, 0), "nest")
            self.assertEqual(goal(phase, 1), "toy")

    def test_visit(self):
        v = response_for(arrival())
        self.assertTrue(v["correct"] and v["entered"] and v["entered_and_relieved"])
        self.assertEqual(v["dwell_after_entry"], 1)
        self.assertFalse(response_for(arrival("extinguished"))["entered_and_relieved"])
        rows = arrival()
        rows[1]["after"]["learner"]["body"]["temperature_stress"] = .3
        self.assertFalse(response_for(rows)["entered_and_relieved"])

    def test_no_credit_for_crossing_or_return(self):
        rows = arrival()
        self.assertFalse(response_for(rows[:1])["entered_and_relieved"])
        again = deepcopy(rows[-1])
        rows[-1]["after"]["learner"]["pos"] = [0, 0, 0]
        self.assertFalse(response_for(rows + [again])["entered_and_relieved"])

    def test_not_a_choice(self):
        for case in ("no alternative", "already there", "did not move"):
            with self.subTest(case=case):
                rows = arrival()
                if case == "no alternative":
                    rows[0]["decision"]["offers"].pop(1)
                elif case == "already there":
                    rows[0]["before"]["learner"]["pos"][0] = .08
                else:
                    rows[0]["decision"]["actions"][0]["physical"]["displacement"]["x"] = 0
                self.assertFalse(response_for(rows)["correct"])

    def test_earlier_single_option(self):
        rows = arrival()
        earlier = deepcopy(rows[0])
        earlier["decision"]["offers"].pop(1)
        earlier["after"]["learner"]["pos"][0] = .01
        rows[0]["before"]["learner"]["pos"][0] = .01
        self.assertFalse(response_for([earlier, *rows])["correct"])

    def test_lesson(self):
        r = dict(focus=0, phases={"lesson": dict(totals=dict(nest_dwell=20, toy_dwell=5, nest_relief_ticks=2,
                                                               nest_stress_drop=-.1, witnessed_peer_at_nest=10))})
        self.assertTrue(lesson(r)["visited_both"])
        self.assertTrue(lesson(r)["peer_at_warm_site"])
        self.assertFalse(lesson(r)["directly_relieved"])

    def test_same_opening_and_replay(self):
        g = panel()
        self.assertTrue(contrast(g, "retained")["switched_with_relief"])
        g[1, "delayed"]["openings"]["retained"] = {"pos": [2, 0, 1]}
        self.assertFalse(contrast(g, "retained")["controlled"])
        g = panel()
        g[1, "early"]["exact"] = False
        self.assertFalse(contrast(g, "retained")["switched_over_control"])

    def test_control_and_missing(self):
        g = panel()
        for i in (0, 1):
            g[i, "delayed"]["responses"]["retained"]["correct"] = True
        self.assertFalse(contrast(g, "retained")["switched_over_control"])
        g[0, "early"]["responses"].clear()
        self.assertEqual(contrast(g, "retained")["unavailable"], [0])

    def test_peer_present(self):
        g = panel()
        g[1, "early"]["responses"]["retained"]["isolated"] = False
        self.assertFalse(contrast(g, "retained")["controlled"])

    def test_held_lesson_is_not_an_independent_probe(self):
        rows = arrival()
        rows[1]["lead"] = 1
        with self.assertRaises(ValueError):
            response_for(rows)

    def test_sequence_requires_success_in_the_same_group(self):
        good = dict(switched_over_control=True, switched_with_relief=True)
        cases = {name: good for name in ("immediate", "retained", "reversed", "heat_swap")}
        cases["extinguished"] = dict(switched_over_control=True, switched_with_relief=False)
        self.assertIsNone(persistence(cases)["transferred_with_relief"])
        cases.update(moved=good, appearance=good)
        self.assertTrue(persistence(cases)["transferred_with_relief"])
        for phase in cases:
            with self.subTest(phase=phase):
                self.assertFalse(persistence({**cases, phase: dict(unavailable=[4])})["transferred_with_relief"])

    def test_refuse_edited_window(self):
        rows = arrival()
        data = summarize(rows)
        with self.assertRaises(ValueError):
            response("retained", 0, rows[:1], data)


if __name__ == "__main__":
    unittest.main()
