import sys
sys.path.insert(0, "/home/mccuseradmin/s5000/arena_alloc")
import install_arena_alloc as iaa
iaa.install(arena_mb=1024)
print("INSTALL OK", iaa.stats(), flush=True)
