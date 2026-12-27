# HumanForge

HumanForge is a real-time 3D character editor for Windows. Drag on the body or face to change proportions, fit clothing, adjust skin and hair, and preview motion under five lighting setups.

> This is nowhere near perfect, and I encourage people to fork it on their own, I hope you share your edits though. Many things need work but as I previously relied on makeuhman, I hope this can simply provide a better base to work with.

![Emeka Bright in the Hair editor with the hairstyle browser and lighting controls visible](https://cdn.jsdelivr.net/gh/Rubert662/HumanForge@94544d1f2990b18d32ef56a6a825bbe3c9adc86f/docs/images/hair-editor.jpg)

## Known difficulties

1. **Random characters.** Randomly generated people often look either generic or unrealistic. It takes some tweaking to make them look as realistic as the character pictured above. Even so, we believe HumanForge is a major step up from MakeHuman.
2. **Lighting.** The lighting in the editor flickers, and you may see some visual artifacts.
3. **Rigging, clothing, and hair.** Rigging is experimental and untested. I didn’t ask for it, but Claude included it, so I wouldn’t rely on it.

   The clothing and hair library is pretty basic, and the quality isn’t great yet. Once I have more usage available, I hope to have Opus handcraft each garment and haircut.

4. **The UI might suck, sorry.**

## Build and run

Use Windows x64, Visual Studio 2022 Build Tools with Desktop development with C++, Ninja, CMake 3.28 or newer, Git and the Vulkan SDK with `glslc`. The renderer requires Vulkan 1.3. Open an x64 Native Tools command prompt in the repository root and run

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target HumanForge --parallel 4
bin\HumanForge.exe
```

The first configuration fetches the pinned dependencies in [Dependencies.cmake](cmake/Dependencies.cmake). Keep the generated `bin/` folder next to `content/`. After building, double-click **Open HumanForge.bat** to start it again. Run `bin\HumanForge.exe --smoke` for a hidden-window test that waits for the model and checks 60 rendered frames, walking, running and lighting changes. It uses 512-pixel skin textures to keep the check small.

## Controls

| Do this | With |
|---|---|
| Change a part | Drag on the body or the face; sideways makes it bigger, up and down moves or tones it |
| Turn, come closer | Drag beside the person, mouse wheel. Controller: right stick, left stick |
| Body, face, skin, hair, clothes, motion | 1 to 6, or the bumpers |
| A dial | Drag it. Controller: cross up and down picks it, left and right turns it |
| Weeks of training, or of none | Drag along the tape under the person |
| See how they were | Hold "Hold for before", or Y on the controller |
| Undo, redo, someone new | Z, Y, R. Controller: B, X, A |

## Character library

Open **Body → People** to choose from 23 starting characters. You can change any preset before saving your own version.

<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/Rubert662/HumanForge@94544d1f2990b18d32ef56a6a825bbe3c9adc86f/content/ui/tiles/person-zola-pierce.png" width="19%" alt="Zola Pierce">
  <img src="https://cdn.jsdelivr.net/gh/Rubert662/HumanForge@94544d1f2990b18d32ef56a6a825bbe3c9adc86f/content/ui/tiles/person-isaac-grant.png" width="19%" alt="Isaac Grant">
  <img src="https://cdn.jsdelivr.net/gh/Rubert662/HumanForge@94544d1f2990b18d32ef56a6a825bbe3c9adc86f/content/ui/tiles/person-nadia-fox.png" width="19%" alt="Nadia Fox">
  <img src="https://cdn.jsdelivr.net/gh/Rubert662/HumanForge@94544d1f2990b18d32ef56a6a825bbe3c9adc86f/content/ui/tiles/person-kai-ishikawa.png" width="19%" alt="Kai Ishikawa">
  <img src="https://cdn.jsdelivr.net/gh/Rubert662/HumanForge@94544d1f2990b18d32ef56a6a825bbe3c9adc86f/content/ui/tiles/person-thandi-moyo.png" width="19%" alt="Thandi Moyo">
</p>

**Save** writes a recipe under `people/`. **Send to the game** writes `people.json` and six skin images to `exports/` by default. Previous versions go to `backups/`. For direct integration, close the target game and set `HUMANFORGE_EXPORT` to its human content directory containing a valid `people.json` array. A `garments.json` in that directory overrides the bundled wardrobe. The first exported person becomes the starting model. With no exports the editor starts with Alex.

## A new garment

Add one line to `content/human/garments.json`. No model is needed: it is cut on the wearer's own body, so it fits everybody. Heights are metres on a person of 1.78 m and follow whoever wears it. Colours are linear, 0 to 1.

```json
{"name": "red singlet", "kind": "top", "neckFront": 1.40, "neckBack": 1.46, "neckHalf": 0.08, "strap": 0.12, "armhole": 1.25,
 "hem": 0.90, "ease": 0.05, "hang": 0.7, "weave": "interlock", "colour": [[0.45, 0.03, 0.03]], "rough": 0.85, "seed": 4}
```

- `kind`: top, bottoms, sock, shoes, watch, chain, hat or fabric. `rail`: which tab it hangs in.
- `ease`: how loose, as a share of the body's own girth; below zero it is tight. `limbEase`: the same for sleeves and legs. `hang`: how far it falls straight instead of following the body.
- `sleeve` or `strap` and `armhole` for a top; `waist` and `leg` (the height of its end) for bottoms.

![The same shorts at three lengths, from upper thigh to below the knee](https://cdn.jsdelivr.net/gh/Rubert662/HumanForge@94544d1f2990b18d32ef56a6a825bbe3c9adc86f/docs/images/garment-length.jpg)

*Changing the leg length moves the hem while keeping the waistband in place.*

- `weave`: see `weaves` in `src/human/garment.cpp`; jersey, rib, twill, interlock are there. `pattern`: plain, stripe, hoops, pinstripe, check, plaid, dots, tiedye, floral, leopard, ombre, block, chevron, heather, wash, camo, denim. `print`: sun.
- `thick`, `hemThick`: metres. `worn`: 0 new to 1 old.

- `sleeve` is measured from the shoulder joint; the wrist lies at 0.46. A strap is never narrower than 1.8 cm where it crosses the shoulder.
- `whole` makes a top a bodysuit, cut along `brief` at the leg; `racer` draws the back together; `yoke` is a flat band; `slant` cuts legs higher at the side.

**A fabric** is a line of kind `fabric` with only what the cloth is: `weave`, `weaveTile`, `rough`, `sheen`, `thick`, `bend`, `crease`, `relief` (corduroy, waffle, cable, mesh, terry, quilt, ribbed, slub). A garment names it in `fabric`; in the editor any garment can be made of any of them.

**A hat** has a `style`: cap, beanie, bucket, sun, visor or band. Hair under it is pressed flat and a tail comes out below.

**A haircut, build or outfit** for the menus and for random people is a line in `content/presets/hair.json`, `bodies.json` or `outfits.json`.

## Source and licensing

The editor and its window loop live in `src/forge.cpp`. The mesh, skin, hair and garment tools are in `src/human/`. The Vulkan renderer and shaders are in `src/render/` and `shaders/`. The body atlas and menu thumbnails are supplied as ready-to-use assets. Their original authoring tools are outside this distribution.

HumanForge project code is licensed under [Apache-2.0](LICENSE). See [third-party notices](THIRD_PARTY.md) for dependency and content credits.
