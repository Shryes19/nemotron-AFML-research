"""TextWorld wrapper: text cleaning and task types (CPU, does not need TextWorld installed)."""
from wm.envs.textworld_env import TextWorldEnv, clean


def test_clean_drops_status_bar():
    assert clean("You open the fridge.\n\n\n> -= Kitchen =-0/3") == "You open the fridge."


def test_clean_keeps_room_title_and_text():
    assert clean("-= Kitchen =-\nYou see a table.\n\n") == "-= Kitchen =- You see a table."


def test_clean_keeps_result_but_drops_restart_menu():
    raw = "You burned it!\n\n\n                *** You lost! ***\n\nYou scored 1. Would you like to RESTART or QUIT?\n> -= Kitchen =-1/9"
    assert clean(raw) == "You burned it! *** You lost! ***"


def test_clean_drops_score_text():
    assert clean("You dice the parsley.\n\nYour score has just gone up by one point.\n") == "You dice the parsley."
    assert clean("Done. You scored 1 out of a possible 3, in 5 turns. Bye.") == "Done. Bye."
    assert clean("What's the point of an empty stove?") == "What's the point of an empty stove?"


def test_clean_handles_missing_text():
    assert clean(None) == ""


def test_task_type_is_the_family():
    assert TextWorldEnv().task_type_of("cookcut_s3001") == "cookcut"
