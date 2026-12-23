"""Write TextWorld's split files from the games on disk (run after make_textworld_games.sh).

Seeds ending in 001-002 are training games, 501-515 are held-out games.
splits/textworld_test_new_foods.json lists the held-out games whose recipe uses no training recipe food.
"never_in_training" is true if those foods are also in no training game at all, not even unused in a room.
"""
import glob
import json
import os

ids = sorted(os.path.basename(g)[:-3] for g in glob.glob("data/raw/textworld_games/*.z8"))
train = [i for i in ids if int(i.split("_s")[1]) % 1000 < 500]
test = [i for i in ids if i not in train]
for name, split in (("train", train), ("test", test)):
    with open("splits/textworld_%s.json" % name, "w", newline="\n") as f:
        json.dump([{"item_id": i} for i in split], f, indent=2)
        f.write("\n")
with open("splits/textworld_games12.txt", "w", newline="\n") as f:
    f.write("\n".join(train) + "\n")


def recipe_foods(game):
    return {i[0] for i in game["metadata"]["ingredients"]}


def all_names(game):
    return {info["name"] for _, info in game["infos"] if info["name"]}


games = {i: json.load(open("data/raw/textworld_games/%s.json" % i, encoding="utf-8")) for i in ids}
train_recipe = set().union(*(recipe_foods(games[i]) for i in train))
train_any = set().union(*(all_names(games[i]) for i in train))
new = [{"item_id": i, "never_in_training": not recipe_foods(games[i]) & train_any}
       for i in test if not recipe_foods(games[i]) & train_recipe]
with open("splits/textworld_test_new_foods.json", "w", newline="\n") as f:
    json.dump(new, f, indent=2)
    f.write("\n")
print(len(train), "train,", len(test), "test,", len(new), "test with only new recipe foods,",
      sum(n["never_in_training"] for n in new), "of them never in training")      # expect 12, 90, 14, 8
