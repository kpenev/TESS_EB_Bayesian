"""Define constants containing the paths to various input files."""

from os import environ, path

data_dir = path.join(path.dirname(path.dirname(path.abspath(__file__))), "data")

grav_dark = {"TESS": path.join(data_dir, "claret_gravity_darkening_TESS.fits")}
cmd_data_fname = path.join(data_dir, "isochrone_data_{photsys}.ssv")
# Where the memory mapped binary copies of the isochrone grids are kept (see
# CMDInterpolator). None means next to the text files. Cluster job scripts set
# ISOCHRONE_BINARY_DIR to a directory in node-local memory (/dev/shm), so the
# grids are never read over a networked file system while sampling.
isochrone_binary_dir = environ.get("ISOCHRONE_BINARY_DIR")
gaia_extinction_model = path.join(
    data_dir, "dustapprox", "oct2025_a0r0_gaia_dr3_kurucz_F99_teff_A0_R0.ecsv"
)
prsa_ebs = path.join(data_dir, "prsa_ebs.fits")
# Gaia archive login: the user name on the first line, the password on the
# second (astroquery's credentials file format). Kept outside the repository;
# GAIA_CREDENTIALS overrides the default location. Without the file, queries
# run anonymously.
gaia_credentials = environ.get(
    "GAIA_CREDENTIALS", path.expanduser("~/.gaia_credentials")
)

cache_db = path.join(data_dir, "mcmc_cache.sqlite")


results_dir = path.join(
    path.dirname(path.dirname(path.abspath(__file__))), "results"
)
jobs_db = path.join(results_dir, "slurm_jobs.sqlite")

jktebob = {
    "template": path.join(data_dir, "jktebob_{mode}_template.in"),
    "inputfname": path.join(results_dir, "tess{tic_id}_jktebob_{mode}.in"),
    "inlcfname": path.join(results_dir, "tess{tic_id}_mag_v_time.dat"),
    "paramfname": path.join(results_dir, "tess{tic_id}_jktebob_{mode}.par"),
    "outlcfname": path.join(results_dir, "tess{tic_id}_jktebob_{mode}.out"),
    "fitlcfname": path.join(results_dir, "tess{tic_id}_jktebob_{mode}.fit"),
}
# The chains being sampled, and the prepared starting walkers they are copied
# from when a sampling job is created (new_sampling.py, continue_sampling.py).
samples = path.join(results_dir, "samples", "tess{tic_id:d}_samples.h5")
samples_seeded = path.join(
    results_dir, "samples_seeded", "tess{tic_id:d}_samples.h5"
)
# The results of post-processing a chain (postprocess.py).
postprocess = path.join(
    results_dir, "postprocess", "tess{tic_id:d}_postprocess.h5"
)
# Where a sync moves the post-processing files and review panels of targets
# whose results are not for their latest sampling (TEC-162): the layout of
# results_dir, one copy of each file (a later one overwrites it). Like the
# other large result directories, a link to a data disk.
stale_archive = path.join(results_dir, "stale")
release = path.join(results_dir, "release", "tess{tic_id:d}.fits")
# The zips of 100 release files uploaded to Zenodo (TEC-160).
release_batch = path.join(results_dir, "release", "release{batch:03d}.zip")
# The check of each release against its post-processing (not public).
release_check = path.join(results_dir, "release_checks", "tess{tic_id:d}.pdf")
# One row per post-processing region of each released target (git tracked).
region_table = path.join(data_dir, "region_weights.tsv")
convergence_pickle = path.join(
    results_dir, "archived", "tess{tic_id:d}_archived.pkl"
)

slurm_fname = path.join(
    path.dirname(data_dir), "slurm", "{hpc}", "{mode}_{job_name}.slurm"
)

launcher_fname = path.join(
    path.dirname(data_dir),
    "slurm",
    "{hpc}",
    "launcher_commands_{job_name}.txt",
)
render_dir = path.join(results_dir, "render")
