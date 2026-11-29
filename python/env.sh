# Use with:  source env.sh   (from this python/ folder, in each new Terminal tab)
# Keeps uv, its downloaded Python, its cache and this project's venv on the external drive.
export PATH="/Volumes/fast/.uv-bin:$PATH"
export UV_CACHE_DIR=/Volumes/fast/.uv-cache
export UV_PYTHON_INSTALL_DIR=/Volumes/fast/.uv-python
cd /Volumes/fast/projects/NHANES_metals_BP_ML/python
[ -f .venv/bin/activate ] && source .venv/bin/activate
