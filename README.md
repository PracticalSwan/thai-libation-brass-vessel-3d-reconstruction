# Thai Libation Brass Vessel 3D Reconstruction

A completed CSX4213 Computer Vision project at Assumption University. It reconstructs a photographed Thai brass libation vessel without manually redesigning its shape.

## Final deliverable

The final course model, **V139**, is available in [submission](submission/): a textured [GLB](submission/Thai_Libation_Vessel_Final.glb), a [PLY geometry export](submission/Thai_Libation_Vessel_Final.ply), preview images, and [checksums](submission/SHA256SUMS.txt). Fetch Git LFS assets when cloning for access to the actual model files.

## How it was made

The workflow separates geometry capture from brass appearance capture. It uses Grounding DINO and SAM 2.1 for segmentation, ALIKED and LightGlue for feature matching, COLMAP for camera estimation and dense reconstruction, and Blender for scan-preserving preparation and export.

- [Project report](docs/PROJECT_REPORT.md): capture design, pipeline, results, and limitations.
- [Technical documentation](docs/README.md): supporting records and reproducibility.
- [Project closeout](docs/closure-summary.md): what was preserved and the submission integrity check.
