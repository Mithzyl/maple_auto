"""Download the initial monster and generic-character sprite assets."""

from __future__ import annotations

import argparse
from pathlib import Path

from maple_auto.assets import AssetDownloadError, CharacterLoadout, MapleStoryIoClient


DEFAULT_MOB_NAMES = (
    "Snail",
    "Blue Snail",
    "Red Snail",
    "Shroom",
    "Orange Mushroom",
    "Slime",
    "Pig",
    "Ribbon Pig",
    "Stump",
    "Dark Stump",
    "Axe Stump",
    "Dark Axe Stump",
    "Octopus",
    "Green Mushroom",
    "Horny Mushroom",
    "Blue Mushroom",
    "Zombie Mushroom",
    "Jr. Necki",
    "Curse Eye",
    "Evil Eye",
    "Cold Eye",
    "Wild Boar",
    "Fire Boar",
    "Lupin",
    "Zombie Lupin",
    "Bubbling",
    "Jr. Wraith",
    "Wraith",
)
DEFAULT_CHARACTER_LOADOUTS = (
    CharacterLoadout(2000, (1040002, 1060002, 1072005, 1002943)),
)


def parse_character_loadout(loadout_text: str) -> CharacterLoadout:
    """Parse ``skin_id:item_id,item_id`` into a validated character loadout."""

    try:
        skin_text, item_text = loadout_text.split(":", 1)
        skin_id = int(skin_text)
        item_ids = tuple(int(item.strip()) for item in item_text.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "character loadout must be skin_id:item_id,item_id"
        ) from error
    if skin_id <= 0 or not item_ids or any(item_id <= 0 for item_id in item_ids):
        raise argparse.ArgumentTypeError("character loadout IDs must be positive")
    return CharacterLoadout(skin_id, item_ids)


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the asset downloader command-line parser."""

    parser = argparse.ArgumentParser(
        description="Download alpha-preserving MapleStory.io training sprites."
    )
    parser.add_argument(
        "--asset-root",
        type=Path,
        default=Path("data/assets"),
        help="Output directory for source sprites and asset_registry.json.",
    )
    parser.add_argument(
        "--mob",
        action="append",
        dest="mob_names",
        help="Mob display/class name; repeat for multiple classes.",
    )
    parser.add_argument(
        "--character-loadout",
        type=parse_character_loadout,
        action="append",
        help="Reproducible skin and equipment IDs; repeat for multiple loadouts.",
    )
    parser.add_argument("--skip-characters", action="store_true")
    parser.add_argument("--region", default="GMS")
    parser.add_argument("--version", default="65")
    parser.add_argument("--character-version")
    return parser


def download_requested_assets(args: argparse.Namespace) -> None:
    """Resolve requested mob names and download all sprites into one registry."""

    client = MapleStoryIoClient(
        region=args.region,
        version=args.version,
        character_version=args.character_version,
    )
    mob_names = args.mob_names or list(DEFAULT_MOB_NAMES)
    mobs = client.find_mobs(mob_names)

    for mob in mobs:
        written_paths = client.download_mob_sprites(mob, args.asset_root)
        print(f"mob={mob.name!r} id={mob.mob_id} sprites={len(written_paths)}")

    character_loadouts = [] if args.skip_characters else (
        args.character_loadout or list(DEFAULT_CHARACTER_LOADOUTS)
    )
    character_paths: list[Path] = []
    for loadout in character_loadouts:
        character_paths.extend(client.download_character_sprites(loadout, args.asset_root))
    print(f"generic_character_sprites={len(character_paths)}")

    registry_path = client.write_asset_registry(
        args.asset_root,
        mobs,
        character_paths,
        character_loadouts,
    )
    print(f"registry={registry_path.resolve()}")


def main() -> None:
    """Run the asset downloader and surface validation failures to the shell."""

    parser = build_argument_parser()
    try:
        download_requested_assets(parser.parse_args())
    except (AssetDownloadError, ValueError) as error:
        parser.exit(1, f"asset download failed: {error}\n")


if __name__ == "__main__":
    main()
