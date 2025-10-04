import json
from pathlib import Path


class PokeDex:
    def __init__(self, lang, pokedex_dir=None):
        self.lang = lang
        self.f_names = None
        self.pkmn = None

        # Use provided directory or default to PokeDex folder in project root
        if pokedex_dir is None:
            # Get the directory where this file is located
            self.pokedex_dir = Path(__file__).parent.absolute()
        else:
            self.pokedex_dir = Path(pokedex_dir)

        self.prep_data()

    def prep_data(self):
        # Load folder names
        with open(self.pokedex_dir / 'f_names.json') as f:
            self.f_names = json.load(f)

        # Load appropriate language file
        with open(self.pokedex_dir / f'{self.lang}.json') as f:
            self.pkmn = json.load(f)

    # Return all folder names
    def all_f_names(self):
        return self.f_names

    # Return all pokemon
    def all(self):
        return self.pkmn

    # Get Id of pokemon from name
    def getId(self, name):
        return self.pkmn.index(name)

    # Get name of pokemon from Id
    def getName(self, id):
        return self.pkmn[id]
