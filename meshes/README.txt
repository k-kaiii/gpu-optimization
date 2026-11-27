Put the mesh files here. Download links are in ../README.md, under "Mesh files".

run_sweep.bat (Windows)
  required: stanford-bunny.obj and xyzrgb_dragon.obj
  optional: dragon_vrip.ply
  other files, such as bun_zipper.ply, are ignored

run_sweep.sh
  runs whichever of these it finds: bun_zipper.ply, stanford-bunny.obj, xyzrgb_dragon.obj, dragon_vrip.ply
  keep only one bunny file, or the bunny runs twice
