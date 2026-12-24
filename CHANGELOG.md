# Changes

## Unreleased

- **Make it printable does the whole job.** One press takes off the scan table, deletes stray bits, closes the holes, repairs the surface and puts the model on the bed. If the model is still broken it is rebuilt as one solid. One Undo brings everything back. The plan with its ticks and presets is still there, as Clean up in Advanced mode.
- **Holes close with a smooth patch.** The patch carries on the curve of the surface around it, and nothing outside the hole moves. An end that was cut straight gets a flat lid.
- **Fill holes works on the model.** Every hole gets a ring. Amber ones will be filled, blue ones stay open, and a click switches one.
- **No question before you start.** The printer is asked for once the model is fixed.
- **Save as STEP.** A new line in the Export menu turns a scan of a simple part into a real CAD file. MeshRight closes, squares up and redraws the part on a copy, checks it against your scan and writes the file, so there is nothing to set and your model does not change. If one area does not match, it asks before saving. If the shape is too curved for CAD, it says so. It works offline.
- **Save as STEP tells you what it guessed.** If a wide gap in the scan had to be closed, or the table was taken off, it says so and asks you to look before saving. A very small part is held to a much finer match.
- **Big scans.** Tested on real scans from 291,000 to 5.2 million triangles. The model shows first and the slowest check finishes in the background, so no check is skipped for size. Holes are mended using only the surface around them, so the rest of the scan stays exactly as it was.
- **Holes that touch at a corner now close.** They used to leave a tangled edge behind.
- **"The surface moved" is measured exactly.** The old figure included the spacing of its own measuring points, so it could read 0.4 mm when nothing had moved.
- **No full marks for a skipped check.** If a check could not be done, the score and the verdict say so.
- **CAD check and Rebuild as a clean part take a raw scan.** They close and square up a copy first. Before, a tilted scan was called an organic shape.
- **A repair never costs you an arm.** On a badly tangled figure the crossing repair could drop a limb. Now the outline has to stay put, or the model is rebuilt another way.
- **Even out triangles cannot fill the memory.** Long thin triangles used to be cut into millions of pieces.
- Heavy smoothing keeps the size of a model with few triangles.
- **A hollow model stays hollow.** Turning wrong-way triangles outwards used to turn the inside wall as well, which filled the hollow.
- **One question about the table.** When the bottom of a scan is a wide flat sheet, Make it printable asks if it is the table. A hat with a brim can say no.
- **Taking the table off keeps the height and the holes.** The cut stays clear of the table, and the walls are then carried back down to it. A hole right through the part stays a hole.
- **Even out triangles keeps thin walls apart.** The two sides of a thin wall could be taken for one. A thin tube now comes out closed, with its material.
- A model with some triangles facing the wrong way is no longer called ready to print.
- **Make it printable owns up.** If a tangle can only be removed by filling a hollow model solid, it leaves the hollow alone and says so.
- **Holes through a part survive.** A part scanned without its underside gets one flat lid, with the holes through it left open. Tiny folds in a noisy scan are smoothed open, where cutting them out could close a hole.
- **A mug or vase with a broken rim stays open.** A ragged or partly missing rim is cut level and closed as a wall, where the opening used to be sealed over. A part with a rounded bottom edge and no base gets a flat base.
- **Much less memory on uneven models.** A model with a few huge triangles and thousands of tiny ones could use over 10 GB. The same models now need about 1 GB.
- **A saved STL or PLY stays closed.** Corners too close together for the file to tell apart could leave a slit, so a model that scored 100 opened again with a fault.
- **Make Solid always ends closed.** On a very fuzzy scan it could leave a few single triangles missing. It is also about twice as quick there.
- Repair a wound, Smooth scan and Scan to print no longer open a closed model whose walls touch.
- **Even out triangles keeps the size.** An open model could come out shorter. On a surface too tangled to even out it now says so, where it used to run without end.
- **No thickness, no pass.** A model whose front and back lie on top of each other is no longer called ready to print, and keeping the overlap of two parts that only touch is refused.
- Removing the scan table no longer fails on some very large models.
- A finished model no longer shows a thin red line along its sharp edges.
- **Save as STEP notices lost detail.** On a big plate, a step or engraving that did not make it into the CAD file is now pointed out.
- **Undo is on the screen on a phone**, messages show in full, and Fill holes no longer opens behind the tools.
- Adding a back to an open sheet leaves its round holes open and says which gaps it filled.
- Make Solid says when it fills a hollow inside.
- Thin rings, frames and brackets beside a model are no longer taken for bits of table.
- Filling one of several holes of the same size fills that one.
- Cutting or adding a flat base leaves no sliver triangles behind.
- Even out triangles at a very high count takes seconds, where it could run for many minutes.
- Closing very wide holes is about twice as quick, and Cancel works during it.
- Half a file gets a plain message instead of a general error.
- Very large sizes are written in full instead of in the 3.3e+05 style.
- **The scan table is spotted.** When a scan still has the table it stood on, MeshRight says so and takes it off. Before, it offered to thicken the scan, which made the table thicker and then called the result ready to print.
- **The model stays in view.** In Simple mode the model is centred in the space above the card, and tips no longer sit on top of it. The card no longer overlaps the size and triangle count.
- **Shorter tools panel.** Scan repair is split into five groups that open when you need them. On a first visit Position and Edit start folded.
- **Tidier on a phone.** The buttons at the top no longer overlap, tips keep clear of the tools, and a wide model fits the screen.
- **The view cube is readable** in dark mode.

## 0.6.0

- **New look.** Dark graphite with an amber accent. Light mode follows your system setting. Same buttons in the same places. Every text colour passes the 4.5:1 contrast check, and every control shows an amber focus ring.
- **Side menu.** In Advanced mode the tools sit in a panel on the left, like a parts list. Each section folds away with one click and stays folded next time. The whole panel folds to a thin Tools strip (or press T). Width, Depth and Height each have a slider next to the box, and a bar at the bottom of the panel holds Undo, Redo and Make it printable.
- **Amber logo.** The cube logo and app icon match the new colours.
- **Progress and Cancel.** Long steps show what they are doing, a bar and the time taken, with a Cancel button. Cancel leaves your model unchanged.
- **Faster.** Clean up on a 330,000-triangle scan went from 38 s to 13 s, and on a rough triangle soup from minutes to seconds. Remove spikes went from 11 s to under 2 s. Saving a project is about twice as fast.
- **Undo uses less memory.** A step that only moves the model shares its triangles with the step before, so more steps fit.
- **Hollow for resin puts drain holes in better places.** Each hole goes at the widest point of a pocket floor, clear of the walls, with a second vent where the floor has room.
- Contributors without the author's own scans can run the real-scan tests: free public models stand in, sized to match.
- Tests and releases install pinned, tested versions (constraints.txt). Ruff lint runs in CI.

## 0.5.0

- **Fill holes can stop at a width.** Set "Only holes up to" in mm and Fill holes closes the small ones and leaves wider openings alone. The receipt says how many it left.
- **Set origin.** A new tool under Take it into CAD moves the model so its middle, its lowest corner or the middle of its underside sits at zero.
- **Fill holes can leave round holes open.** Tick "Leave round holes open" and it fills tears and missed patches but keeps screw holes and bores. The pop-up says how many round holes it found before you run it.
- **Remove spikes.** A new tool under Scan repair presses down the sharp needles a scanner leaves. Only each spike and the points touching it move, and the receipt says how many points that was.
- **Fill holes warns about torn rims.** When a hole has a ragged rim, the pop-up and the receipt say so and point to Repair a wound, which smooths the rim first and gives a cleaner patch.
- Tool settings use plain words. Scan to print, Fill holes and Repair a wound now offer choices such as Light, Standard and Strong. Custom still takes an exact number.
- Fill holes tells you what it will do first. The pop-up says how many holes the chosen size fills and how wide the ones left open are.
- Three picture cards at the top of Scan repair: Print it, Into CAD and Mend a break.
- Before and after. Scan to print, Even out triangles and Prepare for CAD show the model before and after side by side, with the triangle counts.

## 0.4.0

- **CAD check and Rebuild as a clean part.** Two more tools under Take it into CAD. CAD check gives a score out of 100 for how well the model can be redrawn from outlines and round holes, says where any mismatch is, and sends curved, organic shapes to sculpting software with advice. Rebuild as a clean part replaces a scanned mechanical part with a clean one made of straight edges and true circles, and reports how closely it matches the scan. Both work through the AI assistant and `meshright mcp`.
- **Take it into CAD.** Three new tools under Scan repair in Advanced mode. Prepare for CAD cuts the triangle count to what a CAD program can convert, stands the part square on its flat faces and puts the origin under its middle. It stops early, and says so, if going lower would change the shape. Measure for CAD lists the overall size, every flat face, and every round hole and shaft with its diameter, centre and depth. Outline drawing cuts the model at any height and saves the outline as DXF or SVG in millimetres, with round holes as true circles. All three also work through the AI assistant and `meshright mcp`, which gains an `export_outline` tool.
- **Scan repair tools have buttons.** Fourteen tools that only the AI assistant and scripts could reach are now in the browser, under Scan repair in Advanced mode: Scan to print, Remove scan table, Smooth scan, Even out triangles, Fill holes, Repair a wound, Mirror repair, Photo repair, Join a broken piece, Polish seam, Rebuild a broken end, Curvature map, Repair accuracy, Check for a mold and Make a mold.
- **Photo repair uses the photo.** It fills only the holes the photo shows as solid, leaves openings the photo shows as open, and keeps each patch inside the outline of the part. It works from four clicked spots (six or more is better), and a photo taken with the phone turned sideways lines up correctly.
- **Polish seam smooths the seam only.** Join a broken piece remembers where the join is, and Polish seam smooths a narrow band along it without moving anything else. When the join is no longer known it says so and rebuilds the whole model.
- **Repair a wound leaves the rest alone.** It used to smooth the whole model. It now smooths only around the holes it fills.
- **Even out triangles does what it says.** It rebuilds the surface with triangles of similar size, measures the result and reports honestly when a model did not come out more even. Thin plates stay closed.
- **Scan to print hits the triangle count.** The count you ask for is applied again after the model is made solid.
- **Repair accuracy works on a normal install.** It needed an extra package that MeshRight does not install, so it failed for everyone. It now measures the true distance to the original surface with what is already installed.
- **Plainer messages.** Receipts and tool descriptions no longer use terms such as "watertight", "boundary edges" or "95th percentile".
- **Undo memory counts colours**, so a colour scan no longer uses more memory than the limit allows.
- **Batch repair skips an oversized file before copying it to disk.**
- **Newer printers and apps.** Added Bambu Lab H2S, H2D and H2C and Creality K2, K2 Pro and K2 Plus. Creality Print is found on Linux (Flatpak or AppImage). The AI assistant suggests current OpenAI and Gemini models.
- **Projects keep their colours.** A colour scan saved as a project, or recovered after a crash, came back grey. It now reopens in colour.
- **Remove scan table cuts in the right place.** It could mistake a flat part of the object for the table and cut through it. It now finds the widest flat surface at the bottom, cuts cleanly along it, and seals the cut when the model was closed. If the scan was open, the message says the bottom is open and which step closes it.
- **Photo repair takes phone photos.** The old limit of about 3 MB turned away ordinary 12 megapixel photos. The limit is now about 30 MB, and a photo above 64 megapixels gets a plain message.
- **Heat maps no longer replace a scan's colours.** The curvature map and the repair accuracy map are shown in the viewer only. The next step, every export and a saved project use the model's own colours.

## 0.3.1

- **Clean up no longer fails on some scans.** On scans with many small holes, Clean up could stop with "need at least one array to concatenate" after filling small patches. Fixed, with a test.

## 0.3.0

New browser UI, built for people who have never repaired a model before:

- **Simple and Advanced modes**: a switch in the header, remembered between visits.
  Simple shows one card at the bottom with the score, one line on what is wrong and
  one blue button that does the next right thing (fix, stand up, choose printer,
  export). Advanced shows every tool and number in a dock beside the model that
  can be dragged wider or narrower, or hidden with T.
- **Tool rail** on the left: in Simple it holds Fix, Stand up, Size, Measure,
  Printer and More tools; in Advanced it holds the edit tools (Measure, Erase,
  Piece, Cut, Hole, Sculpt, Make a part, Pick bottom).
- **View cube** in the top-right corner, like a slicer: click a face to look from
  that side, Home to go back. Keys 0 to 6 do the same. The View button opens
  problem lines, wireframe, overhangs, rough spots and the cut view.
- **Corner pills**: undo, redo and History bottom-left; size, triangle count and
  Report a problem bottom-right.
- **Wrong units card**: a model that opens a few millimetres across is offered
  "Saved in inches / centimetres / metres" before anything else.
- **One at a time**: step through the problems one by one instead of fixing all
  at once, skipping any you want to keep.
- **Help**: a searchable guide of 45 topics in plain English, every keyboard
  shortcut, and the version. Every control has a plain tooltip saying what it
  does and when to use it.
- **Report a problem**: collects the last error messages, the History steps,
  version, browser and OS into a zip in Downloads and opens a pre-filled email to
  support@steamvibe.com. Your model is only included if you tick the box. Files
  over 20 MB get a note about attaching them.
- Works on tablet (rail and card shrink, dock stacks below the model) and phone.
  On a narrow view the tool bars (Cut, Sculpt and the rest) wrap to several rows
  and the view cube steps aside, so nothing is clipped.
- **Make Solid when Clean up changes nothing**: a file that is a loose pile of
  triangles now gets Make Solid offered after one Clean up that fixed nothing,
  instead of the same button again.
- **Report a file that would not open**: Report a problem is reachable from the
  failure message and from Help, and can attach that file (with your yes).
- **Rail shows the active tool** while Measure, Erase, Cut, Hole, Sculpt or Pick
  bottom is open. Every quick-fix button in the checklist and Problems list has a
  tooltip. Each sculpt stroke reports what it did.
- The "must be closed" message no longer says "cut" when you were adding a hole,
  checking walls or combining; it says what is needed and what to press.
- **Windows app no longer starts as a blank black window**: it prints "Starting
  MeshRight, the first start can take a minute" straight away, and the Windows
  build shows a small splash picture while the single file unpacks.
- **Dropdown lists readable in dark mode**: the open list (printer, material and
  the rest) had light text on a white background; it now has a solid background.

Twelve new actions for scan-to-print, repair, casting and mold making:

- **Check if a mold can be made** (`analyse_mold`): Analyses a part for casting
  feasibility — reports how many mold pieces are needed, flags tiny details that
  won't print in the cavity, and warns about walls that would grip the cast part.
  Simple shapes return a one-click green light; complex shapes get a plain-English
  checklist with sensible defaults.
- **Make a casting mold** (`make_mold`): Builds a split mold ready to print in FDM
  or resin — two (or more) halves with a tapered pour hole, air-vent channels,
  alignment pins and bolt holes around the parting flange. Optional printable
  C-clamps (print two copies) hold the halves together while the material sets.
  Automatically smooths sub-nozzle details for a cleaner cavity, chooses wall
  thickness from the part size, and lays all pieces side-by-side in the viewer.
  Parts with undercuts get a 3-piece mold automatically: top piece plus two
  side pieces that pull out sideways to release the undercut.

- **Even out triangles** (`remesh`): Rebuilds the mesh so all triangles are
  roughly the same size — evenly spaced across the whole surface. Useful after
  scanning (where the scanner packs triangles tightly in some areas and leaves
  gaps in others), before sculpting, or before printing a surface with very
  fine detail. Shape stays the same; only the triangle layout changes.
- **Photo-guided repair** (redesigned): Now takes the photo directly as a
  base64-encoded image — no separate upload step needed. The frontend encodes
  the photo before sending it, so the user just picks the file and clicks match
  points.

Ten new actions for the scan-to-print and repair workflow:

- **Smooth scan** (`smooth_scan`): Taubin filter at light, medium or heavy strength.
  Removes scanner noise without shrinking the model.
- **Remove base** (`remove_base`): Detects the flat scan table via RANSAC-style
  horizontal face clustering and cuts it away, with an adjustable margin.
- **Seam polish** (`seam_polish`): Cleans up rough fracture surfaces after a
  join — removes micro-gaps and fills tiny holes left by the join step.
- **Fill curved** (`fill_curved`): Closes holes with a smooth patch using a
  cotangent Laplacian. Creates multi-ring fills for larger holes so the Laplacian
  can propagate curvature inward from the boundary ring. Falls back to pymeshfix
  for self-intersections the Laplacian step cannot resolve.
- **Deviation map** (`deviation_map`): Colours each vertex by its distance from
  a reference scan, letting you see exactly what the repair changed.
- **Scan to print** (`scan_to_print`): One-click chain — remove base, smooth,
  reduce detail, cleanup, make solid — producing a watertight print-ready solid.
- **Curvature map** (`curvature_map`): Colours the model by local mean curvature
  using the discrete cotangent-weighted Laplacian (Meyer et al. 2003).
  Orange = convex bumps, blue = concave dents, grey = flat.
- **Symmetry repair** (`symmetry_repair`): Detects the bilateral-symmetry plane
  via PCA and damage-score analysis, mirrors the intact half, and replaces the
  damaged side. Works for motorcycle fairings, brackets, housings, and any
  part that should be symmetric but has one side broken or missing.
  Uses manifold3d plane-split for a clean seam; falls back to face-centroid
  splitting for open/damaged input meshes.
- **Repair wound** (`repair_wound`): Designed for break wounds where the
  missing piece is lost. Smooths the jagged wound boundary with a Taubin
  pass, then fills the wound with a curvature-following patch. Different from
  Fill holes — aimed at break wounds, not scan artefacts.
- **Photo-guided repair** (`photo_repair`): Upload a photo of the intact
  part, click 4+ matching points on the photo and on the scan, and MeshRight
  estimates the camera position via DLT projection, finds regions where the
  scan is missing geometry the photo shows as present, and fills them.
  No third-party vision library needed — uses numpy, scipy and PIL.

Hardening, from a code and security audit of the whole backend:

- **Your work survives a crash.** After every step the open model is autosaved
  as a `.meshright` project in the settings folder (the newest 10 are kept).
  New `GET /api/recover` lists them and `POST /api/recover/{file}` reopens one.
  `MESHRIGHT_AUTOSAVE=0` turns it off; `sync` saves inline (for tests).
- **Undo history has a memory cap.** Older steps are dropped once the kept ones
  weigh more than `MESHRIGHT_MAX_UNDO_MB` (default 1500), not only after 20
  steps, so twenty steps on a 100 MB scan no longer hold 2 GB.
- **Batch jobs have a size cap.** A batch stops adding fixed files past
  `MESHRIGHT_MAX_BATCH_MB` (default 4000); the rest are reported as skipped
  with a plain reason instead of the server running out of memory.
- **Settings are written atomically** (temp file, fsync, rename), so a crash
  mid-write cannot leave an empty or half-written settings file.
- **AMF and 3MF are parsed with defusedxml**, so a crafted file with entity
  expansion ("billion laughs") is refused instead of eating memory.
- **`meshright fix` no longer overwrites earlier output** unless `--overwrite`
  is given; files it kept are listed on stderr.
- **Mold receipts say what was left out.** Every mold feature (pins, pour hole,
  vents, bolt holes, clamp slot) used to fail silently; the receipt now carries
  a "Left out:" line with what to do by hand.
- **Alignment pins are now actually added.** The pin union used an operator
  manifold3d does not define, so every mold since 0.3.0 began shipped without
  pins and said nothing. The matching holes also went into the wrong half.
  Pins now sit mid-wall on the negative side of each in-plane axis, clear of
  the bolt holes (which used to drill them away), and the pour hole, vents and
  bolt holes are placed from the parting face rather than the half's bounds, so
  the protruding pins no longer shift them.
- **Real-scan tests** read their models from `MESHRIGHT_TEST_MODELS` instead of
  a hard-coded NAS path, and skip cleanly when it is not set.

Three bugs found by testing on broken scans from the internet:

- **Make Solid works on tiny or metre-scale models.** A scan saved in metres
  (the Stanford bunny is 0.15 "mm" tall) was reduced to a single voxel by the
  0.2 mm grid floor and refused. Models under 30 mm now get at least 150 cells
  across. Scan to print, which ends with Make Solid, works on them too.
- **Rebuild broken end continues an open edge.** Scans of broken parts rarely
  have a flat break face; the surface just stops. Clicking next to an open
  edge now continues the surface from that edge, following its curve, and
  leaves the far end open like the edge was. Works on the open teapot and a
  cut tube; a flat face on a closed model still rebuilds a closed end.
- **Rebuild broken end no longer refuses every open scan.** Its join-up check
  demanded a watertight result, which an open scan (a face scan, an open
  bottom) can never give. It now checks that no open edges were gained or
  lost and the surface still faces one way.

## 0.2.1

- **Hollow for resin is much more reliable.** The hollowed shell now stays
  closed when saved as STL, keeps your wall thickness, and works on models
  that have a shell inside a shell or a ring shape. Pockets that would trap
  resin are found and given extra drain holes. Tiny specks that smoothing used
  to pinch off a pocket are ignored.
- **Fewer false alarms.** The self-crossing check no longer flags triangles
  whose corners sit a rounding step apart (drain holes were triggering it, and
  scores dropped from 94 to 59 for no reason). A hollowed model's inner wall
  is no longer called floating debris.
- **Cleanup removes zero-area triangles** without opening the surface, and
  says when it leaves a big opening alone because it looks like the model's own
  open edge (tick "Also close a big opening" to close it).
- Tested on real scans (Stanford bunny, horse, angel, dragon, happy Buddha) and
  ten community models: all clean up and hollow to one closed solid.

## 0.2.0

- **Ask AI** (optional): connect any AI service (OpenAI, Claude, Gemini,
  OpenRouter, DeepSeek, Mistral, Groq, or Ollama and LM Studio on your own
  computer) and ask about your model. It sees the check report, never the
  model, and nothing changes until you press Apply. Also `meshright ask`.
- **LAS and LAZ** scanner point clouds open. The downloaded app now includes
  the E57, LAS/LAZ and MCP readers.
- Fixes: undo after 20 steps, plain messages instead of raw errors, size caps
  on compressed files, MCP never overwrites without `overwrite`, non-Latin
  file names download, `meshright check` on a folder or a missing file,
  notices for one-colour and very large files, safer release workflows.
- README: 60-second start, Ask AI, troubleshooting, privacy, requirements.
- **Print in colours**: a new Export item, "3MF in colours", groups a colour
  scan into 2 to 8 print colours and writes a 3MF painted for Bambu Studio,
  OrcaSlicer and PrusaSlicer (standard material colours for other viewers).
- **Works with AI apps**: `meshright mcp` is an MCP server offering check,
  Clean up, every action, Print in colours and your printer to Claude Desktop, Claude Code,
  Cursor and the like. `meshright mcp --show-config` prints the settings to
  paste. Install with `pip install "meshright[mcp]"`.
- **More files open**: USD, USDA, USDC and USDZ (iPhone Object Capture) and
  E57 scanner point clouds. Binary USD needs `pip install "meshright[usd]"`,
  E57 needs `pip install "meshright[e57]"`. FBX files get a message saying
  what to export instead.
- **Scanner recognised**: the check says which scanner app made a file
  (Revopoint, Creality, Shining 3D, Polycam, Scaniverse, KIRI, Luma and
  others) and what its scans usually need.
- **Pin clearance** is a printer setting (0.1 to 0.6 mm) and every cut
  receipt says which clearance it used.
- For contributors: `tools/check_library.py` runs the batch fix over public
  test models and writes a results table; releases fail when a packaged app
  grows past 180 MB.

## 0.1.2

- **Show what changed**: a switch under History colours the model green where
  it is as in the original file and red where repairs moved the surface.

## 0.1.1

- Too big for your printer? The checklist offers both Shrink to fit and Split
  into parts.
- Cut parts are numbered in assembly order, engraved on a hidden cut face,
  and MeshRight says which parts join.
- Stand it up can add a flat base instead of cutting the bottom off.
- Flexible preset (TPU) with a stricter wall check.
- Cancel while a big file opens, and a memory warning for very big files.
- A coin beside the model for scale.
- The Windows app builds again.

## 0.1.0

First public version: print-readiness check, one-click Clean up with presets,
Make Solid, orientation tools, printer fit and split to fit, editing tools
(erase, thicken, cut, holes, measure, walls, hollow, bust, sculpt, make a
part, combine, merge scans), colours, several models at once, batch mode,
open in slicer, and one-file apps for Windows, macOS and Linux.
