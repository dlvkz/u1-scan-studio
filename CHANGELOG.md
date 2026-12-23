# Changelog

Earlier versions: see the [Releases](https://github.com/dlvkz/u1-scan-studio/releases) page.

## Unreleased

### Added

- **macOS on Apple Silicon** (macOS 14 or newer). `setup_mac.sh` sets everything up and makes `dist/U1 Scan Studio.app`.
  Models are built on the Mac's own GPU (Metal): about 11.5 min at Standard on an M4 Pro.
- **Building in the cloud** (optional, off by default; Windows, Linux, macOS): *Build on > Cloud (Modal)* builds the model on
  a rented NVIDIA A10 at [modal.com](https://modal.com) with your own account. Everything is tested before the graphics card
  starts, and trained data and finished models are kept there until they have arrived, so that an error does not cost the
  build twice. Setup installs the `modal` package on every system.
- **Dark object** (Auto / Yes / No; `--dark auto|on|off` in `tools/process_scan.py`): black objects lost their upper part
  against the black chassis. The build now recognises them and carves again with a higher threshold. This recovers the
  height; glossy black parts still need a matte, light coating.
- **Delete** a whole scan, or a single model of it, in the scan's page. Refused while a job works on the scan.
- **Files > STL for CAD**: a small closed STL (at most 8,000 triangles, small holes closed) that CAD programs can turn into a
  solid; the full model has far too many triangles for that.
- **Repair** in the scan's page: removes the thin walls and fills the hollows that a build leaves under an object, where no
  photo could see. **Paint** marks other places to repair on the 3-D model. The model before the repair is kept.
- Step, progress bar and time left of running jobs on the **Jobs** page and in **My scans** (on the scan's card and in its
  page), for cloud builds too.

### Fixed

- Object height: light that changes during the measurement (daylight, a lamp) was taken for an object, 262 mm tall in one
  case. The app now compares the last clear height again under the same light.
- Desktop window: when another program uses port 8765, the app takes the next free port instead of showing that program's page.
- Colours in the Orca project (3MF): in bright light, surfaces facing up were overexposed and got the wrong filament (orange
  turned yellow). Such surfaces now take the colour around them.
