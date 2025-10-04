from selenium import webdriver
import time
import requests
import shutil
import os
import argparse

try:
    from config import SCRAPER_CONFIG, POKEMON_NAMES_GEN1
except ImportError:
    # Fallback if config not available
    SCRAPER_CONFIG = {
        'max_images_per_pokemon': 120,
        'scroll_iterations': 100,
        'delay_between_pokemon': 5,
        'delay_between_images': 0.2
    }
    POKEMON_NAMES_GEN1 = []


def save_img(inp, img, i, directory):
    try:
        filename = inp + "_" + str((i-20) + 100) + '.jpg'
        response = requests.get(img, stream=True)
        image_path = os.path.join(directory, filename)
        with open(image_path, 'wb') as file:
            shutil.copyfileobj(response.raw, file)
    except Exception:
        pass


def find_urls(inp, url, driver, directory):
    """
    Find and download images from Google Images.
    Note: This scraper uses outdated selectors and may not work with current Google Images.
    Consider using a modern alternative or updating the selectors.
    """
    driver.get(url)
    scroll_iterations = SCRAPER_CONFIG['scroll_iterations']
    max_images = SCRAPER_CONFIG['max_images_per_pokemon']
    delay = SCRAPER_CONFIG['delay_between_images']

    for _ in range(scroll_iterations):
        driver.execute_script("window.scrollBy(0,10000)")
        try:
            driver.find_element_by_css_selector('.mye4qd').click()
        except:
            continue

    for j, imgurl in enumerate(driver.find_elements_by_xpath('//img[contains(@class,"rg_i Q4LuWd")]')):
        if j > max_images:
            return
        try:
            imgurl.click()
            img = driver.find_element_by_xpath(
                '//body/div[2]/c-wiz/div[3]/div[2]/div[3]/div/div/div[3]/div[2]/c-wiz/div[1]/div[1]/div/div[2]/a/img').get_attribute(
                "src")
            save_img(inp, img, j, directory)
            time.sleep(delay)
        except Exception as e:
            print(f"Error downloading image {j} for {inp}: {e}")
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Scrape Google images for Pokemon')
    parser.add_argument('-s', '--search', default=None, type=str, help='single pokemon name to search')
    parser.add_argument('-d', '--directory', default=str(SCRAPER_CONFIG.get('default_output_dir', './data/scraped_images')),
                        type=str, help='save directory')
    parser.add_argument('--driver-path', default=None, type=str,
                        help='path to chromedriver executable (if not in PATH)')
    args = parser.parse_args()

    # Initialize webdriver
    if args.driver_path:
        driver = webdriver.Chrome(args.driver_path)
    else:
        # Assumes chromedriver is in PATH
        driver = webdriver.Chrome()

    directory = args.directory
    if not os.path.isdir(directory):
        os.makedirs(directory)

    # Use pokemon names from config or fallback to hardcoded list
    pokemon_names = POKEMON_NAMES_GEN1 if POKEMON_NAMES_GEN1 else [
        'Abra', 'Aerodactyl', 'Alakazam', 'Arbok', 'Arcanine', 'Articuno', 'Beedrill',
        'Bellsprout', 'Blastoise', 'Bulbasaur', 'Butterfree', 'Caterpie', 'Chansey',
        'Charizard', 'Charmander', 'Charmeleon', 'Clefable', 'Clefairy', 'Cloyster',
        'Cubone', 'Dewgong', 'Diglett', 'Ditto', 'Dodrio', 'Doduo', 'Dragonair',
        'Dragonite', 'Dratini', 'Drowzee', 'Dugtrio', 'Eevee', 'Ekans', 'Electabuzz',
        'Electrode', 'Exeggcute', 'Exeggutor', "Farfetch'd", 'Fearow', 'Flareon',
        'Gastly', 'Gengar', 'Geodude', 'Gloom', 'Golbat', 'Goldeen', 'Golduck',
        'Golem', 'Graveler', 'Grimer', 'Growlithe', 'Gyarados', 'Haunter', 'Hitmonchan',
        'Hitmonlee', 'Horsea', 'Hypno', 'Ivysaur', 'Jigglypuff', 'Jolteon', 'Jynx',
        'Kabuto', 'Kabutops', 'Kadabra', 'Kakuna', 'Kangaskhan', 'Kingler', 'Koffing',
        'Krabby', 'Lapras', 'Lickitung', 'Machamp', 'Machoke', 'Machop', 'Magikarp',
        'Magmar', 'Magnemite', 'Magneton', 'Mankey', 'Marowak', 'Meowth', 'Metapod',
        'Mew', 'Mewtwo', 'Moltres', 'Mr.Mime', 'Muk', 'Nidoking', 'Nidoqueen',
        'NidoranF', 'NidoranM', 'Nidorina', 'Nidorino', 'Ninetales', 'Oddish',
        'Omanyte', 'Omastar', 'Onix', 'Paras', 'Parasect', 'Persian', 'Pidgeot',
        'Pidgeotto', 'Pidgey', 'Pikachu', 'Pinsir', 'Poliwag', 'Poliwhirl', 'Poliwrath',
        'Ponyta', 'Porygon', 'Primeape', 'Psyduck', 'Raichu', 'Rapidash', 'Raticate',
        'Rattata', 'Rhydon', 'Rhyhorn', 'Sandshrew', 'Sandslash', 'Scyther', 'Seadra',
        'Seaking', 'Seel', 'Shellder', 'Slowbro', 'Slowpoke', 'Snorlax', 'Spearow',
        'Squirtle', 'Starmie', 'Staryu', 'Tangela', 'Tauros', 'Tentacool', 'Tentacruel',
        'Vaporeon', 'Venomoth', 'Venonat', 'Venusaur', 'Victreebel', 'Vileplume',
        'Voltorb', 'Vulpix', 'Wartortle', 'Weedle', 'Weepinbell', 'Weezing',
        'Wigglytuff', 'Zapdos', 'Zubat'
    ]

    # If single search specified, only scrape that one
    if args.search:
        pokemon_names = [args.search]

    print(f"Starting scraper for {len(pokemon_names)} Pokemon...")
    print("WARNING: This scraper uses outdated selectors and may not work with current Google Images.")
    print("Consider updating to use a modern scraping approach or API.\n")

    for i, pokemon in enumerate(pokemon_names):
        print(f"[{i+1}/{len(pokemon_names)}] Scraping images for {pokemon}...")
        poke_name = pokemon + " pokemon plush"
        url = 'https://www.google.com/search?q=' + str(
            poke_name) + '&source=lnms&tbm=isch&sa=X&ved=2ahUKEwie44_AnqLpAhUhBWMBHUFGD90Q_AUoAXoECBUQAw&biw=1920&bih=947'
        pokemon_dir = os.path.join(directory, pokemon)

        if not os.path.isdir(pokemon_dir):
            os.makedirs(pokemon_dir)

        try:
            find_urls(pokemon, url, driver, pokemon_dir)
        except Exception as e:
            print(f"Error scraping {pokemon}: {e}")

        # Take a small break after finishing pokemon folder
        time.sleep(SCRAPER_CONFIG['delay_between_pokemon'])

    driver.quit()
    print("\nScraping complete!")
