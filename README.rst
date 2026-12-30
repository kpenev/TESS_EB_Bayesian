Bayesian Analysis of TESS Eclipsing Binaries
============================================

Bayesian analysis of TESS Eclipsing Binaries Physical Properties

Relevant articles:

* `Verification of Gaia DR3 Single-lined Spectroscopic Binary Solutions With Three Transiting Low-mass Secondaries <https://ui.adsabs.harvard.edu/abs/2023arXiv231007936S/abstract>`_

* `TESSILATOR: a one-stop shop for measuring TESS rotation periods <https://ui.adsabs.harvard.edu/abs/2024MNRAS.533.2162B/abstract>`_

* `A Data-driven Spectral Model of Main Sequence Stars in Gaia DR3 <https://ui.adsabs.harvard.edu/abs/2024arXiv240719016A/abstract>`_

Workflow
--------

Every target moves through the statuses of the review table (``sample_prsa``
in ``scripts/TESS_EBs.db``; the single definition is ``status_names`` in
``scripts/bui/select_ticids/data_model.py``). Parts marked *planned* are agreed
but not built yet (Jira issue in brackets).

====== ================== ===================================================
Status Name               Meaning and who changes it
====== ================== ===================================================
0      unreviewed         Light curve plotted, nothing else. Review in the BUI
                          moves it to *prepare* (good light curve: correct BLS
                          period, deep enough eclipses) or *bad*.
1      bad                Cannot be sampled (e.g. possible exoplanet, eclipse
                          depths inconsistent between sectors). Ignored by
                          everything.
2      prepare            Picked up by ``prepare_batch.sh`` on the
                          preparation machine. Review of its preparation
                          plots moves it to *fix* or *sample*.
3      fix                Ignored by everything.
4      sample             Put in SLURM jobs by ``new_sampling.py`` /
                          ``continue_sampling.py`` to start or extend its main
                          chain.
5      changed_likelihood As *sample*, but its chain restarts under the new
                          likelihood.
6      postprocess        Sampling stopped: post-processed, then reviewed in
                          the BUI, which moves it to *sample*,
                          *changed_likelihood* or *release*, or keeps it
                          here with changed post-processing settings.
7      prepare_failed     Set automatically when a preparation fails (back to
                          *prepare* when one succeeds).
8      release            Accepted: ready for a release file.
9      finished           Release file written (set by the release script).
====== ================== ===================================================

Machines: this review machine (BUI, database, chains to review; source of
truth for statuses and review settings), the preparation machine (128 CPUs,
reached only through a VPN, so its commands are run there by hand) and Juno
(sampling, and post-processing for now). The preparation machine and this
one share a Syncthing folder (``EXCHANGE_DIR``: ``/mnt/data0/TESS_EBs_exchange``
there, ``/mnt/md2/TESS_EBs/exchange`` here); light curves come from the
preparation machine. Juno is reached with ``ssh kxp174430@juno``; its
repository is ``~/projects/git/TESS_EB_Bayesian`` (``git pull`` there after
pushing changes), its environment ``py314``. Commands below run from the
repository's ``scripts/`` directory unless stated otherwise.

1. **Review light curves (status 0).** Render the light-curve plots, start
   the BUI and review::

       python3 bui/select_ticids/plots.py lightcurve --table-name sample_prsa --num-parallel 8
       cd bui && python3 manage.py runserver 8001

   then open ``http://localhost:8001/select_ticids/sample_prsa/lightcurve/``
   and set each target to *prepare* or *bad*.

2. **Prepare (status 2).** First sync here, so the preparation machine gets
   the current statuses, exclusions and bad-SED settings (step 5)::

       python3 sync_jobs.py --exchange-dir /mnt/md2/TESS_EBs/exchange

   On the preparation machine (as ``kpenev``, environment ``tess-ebs``), start
   a batch; rerunning resumes, and picks up targets added since::

       EXCHANGE_DIR=/mnt/data0/TESS_EBs_exchange setsid nohup ./prepare_batch.sh OUTPUT_DIR [--priority TIC_LIST] > OUTPUT_DIR.log 2>&1 < /dev/null &

   Each finished target is exported to the exchange folder. Here, install
   the exported targets for review (failed preparations get status 7)::

       python3 install_prepared.py /mnt/md2/TESS_EBs/exchange

3. **Review preparations.** In the BUI,
   ``http://localhost:8001/select_ticids/sample_prsa/prepare/``: set each
   target to *sample* or *fix*; data exclusions and bad-SED settings changed
   there are applied with "apply and re-prepare", which queues a new
   preparation.

4. **Sample (status 4, 5).** Sync here first (step 5): it pushes the light
   curves, prepared samples files and cache rows of the targets to sample to
   Juno. On Juno, from ``scripts/`` (``conda run -n py314 python3 ...``),
   create a job group or refill an existing one::

       python3 new_sampling.py sample_prsa --hpc juno --nodes-per-job 8 --num-jobs 4 -d "DESCRIPTION" --update-git-hash
       python3 continue_sampling.py JOB_GROUP --update-git-hash [--add-jobs N]

   and submit the SLURM file each prints (``sbatch slurm/juno/...``).
   ``continue_sampling.py`` swaps targets no longer to be sampled (e.g. status
   6) out of the group's jobs and fills the slots with targets to sample.
   Each target runs ``mcmc_sampling.py``, retried up to 100 times per job.
   At its start it refuses a target not in a job group, or whose status is
   not the one its job file expects (exit code 4; the job stops retrying
   it). After the first batch of steps of a run is saved, it sets the
   status to 6 (from 4 or 5). The retry loop reads the status after each
   attempt and continues with ``--continue-status 6`` once a run flipped it.
   A status-6 target left in its job slot is refused by the next job run, and
   its slot stays idle until ``continue_sampling.py`` swaps it out.

5. **Sync (any time; after reviews, before and after jobs).** Here::

       python3 sync_jobs.py --exchange-dir /mnt/md2/TESS_EBs/exchange [--dry-run] [--no-download] [--no-render]

   It exports database snapshots for the preparation machine, pushes the
   targets' data to Juno, merges the statuses of both machines (asking about
   conflicts), copies Juno's job assignments here, sends the post-processing
   settings tables to Juno, downloads the samples and post-processing files of
   the status-6 targets (into ``results/samples`` and ``results/postprocess``,
   links to ``/mnt/md2/TESS_EBs/gen2/finished_samples`` and
   ``/mnt/md2/TESS_EBs/gen2/postprocess``), records their verdicts in
   ``postprocess_prsa``, and starts rendering missing or outdated review
   panels in the background (log in ``results/logs/``). Juno must have
   pulled the current code, since the sync runs ``sync_jobs.py`` there. The
   first sync ever needs ``--no-baseline``. Status-6 targets assigned to a
   running sampling job are not downloaded: their chains may still be
   written, so they come at the first sync after that job's run ends. (A
   pending job cannot write them: it refuses targets already at status 6.)

6. **Post-process (status 6).** On Juno (for now; eventually the preparation
   machine), write the job and submit the SLURM file it prints::

       python3 new_postprocess_job.py [--order TIC_LIST_FILE] [--nodes-per-job 2]

   It takes every status-6 target whose post-processing file is missing, is
   for a shorter chain, or ran with other settings (the review's, or the
   defaults where the review set none), and passes each its settings. A
   converged file is compared only on the accepted error and the declared
   regions; the caps and margins matter only to unconverged ones. Targets
   listed in the order file (e.g. those expected to take longest) go first.
   A target can also be post-processed by hand::

       python3 postprocess.py TIC --local-chains --num-parallel 16

   Targets assigned to a running sampling job get one post-processing job
   per such sampling job, with that job's SLURM name and
   ``--dependency=singleton``, so it starts only after the sampling job ends
   (all the SLURM files are printed; submit each). All other targets share
   one job: a pending sampling job cannot write their chains, since its runs
   refuse targets already at status 6. A post-processing file whose results are for a
   shorter chain (the main chain was extended) is deleted and
   post-processing starts afresh; the next sync then deletes the region
   decisions made for the old chain.

   What ``postprocess.py`` does (design and reasons: Jira TEC-164): it splits
   the walkers' positions into groups at gaps that walkers do not mix across,
   and weighs the large groups (a median of at least 32 walkers present) by
   bridge sampling of the main chain. Small groups are dropped as long as
   their weights cannot add up to more than the accepted error, relative to
   the heaviest large group. Each other small group gets a local chain, and
   is divided if that shows separate places: the largest part keeps the
   group's number, the others get the next free ones.
   A dropped group's number is not used again, so numbers can be missing from
   the list of weights.

   Local chains only run if the main chain has at least 1,000,000 steps
   (``--local-chain-min-main-steps``), or if every error that only more
   main-chain sampling can reduce is below twice the accepted one
   (``--local-chain-max-error-factor``). Otherwise the target asks for more
   main-chain sampling, and its review reason names the small groups that
   have no weights yet.

   Do not ``git pull`` on Juno while a post-processing job runs there.

7. **Render review panels.** Automatic after a sync (step 5). By hand::

       python3 bui/select_ticids/plots.py best --table-name sample_prsa --limit-to-statuses 6 --num-parallel 4
       python3 bui/select_ticids/plots.py convergence --table-name sample_prsa --limit-to-statuses 6 --num-parallel 8
       python3 bui/select_ticids/plots.py corner --table-name sample_prsa --limit-to-statuses 6 --num-parallel 4

   Panels newer than their source files are kept.

8. **Review post-processing.** In the BUI,
   ``http://localhost:8001/select_ticids/sample_prsa/sampling/``: the best
   fit, the post-processing figure, the parameter table of the combined
   posterior, the table of each quantile's error by what extending would
   reduce it, the groups' corner plot, and the post-processing settings form.
   Set *release* to accept, *sample* to extend the main chain,
   *changed_likelihood* to restart it, or keep the target at *postprocess*
   and save changed settings (draw and local-chain caps, accepted error,
   main-chain and local-chain margins, note, local chains declared
   converged); the next post-processing job then reruns it. A margin is in
   (0, 1], 1 switching it off, and the local-chain margin is at least the
   main-chain one; with the main-chain margin at 1, a target goes back to
   main-chain review only if no number of draws could converge it.

9. **Release (status 8).** Here, release the accepted targets::

       python3 prepare_sample_release.py [TIC ...] [--release-samples 100000] [--overwrite]
       python3 fill_found_details.py [--num-parallel 4]

   Without TICs it takes every status-8 target. For each, it writes the
   release file, or keeps one newer than the target's samples and
   post-processing files (``--overwrite`` writes it again) after checking it
   has the current groups. A status-8 target then gets its rows in
   ``data/region_weights.tsv`` (one per post-processing region: kind, bridge
   weight against the chain fraction, walkers, likelihood, cost; columns
   described in ``region_table.py``; commit it to git by hand) and status 9
   (finished). A target that fails keeps its status, the others go on, and
   the failures are listed at the end. Post-processing files from before
   2026-12-07 lack how their regions were found (split dips and crossing
   rates, isolated sets' closest approach), so those columns stay blank
   until ``fill_found_details.py`` fills them in by redoing the grouping
   (minutes and a few GB per target); rerun it after each release.

   Each file (``results/release/tess<TIC>.fits``) holds equally weighted
   samples of the combined posterior (extension SAMPLES: the physical
   parameters, ``log_prob`` and ``group``) and a summary per group (GROUPS:
   each parameter's median, values at -1 and +1 sigma, and value at the
   group's maximum posterior). Groups are the post-processing regions,
   numbered from 1 in decreasing weight; their weights (adding up to 1) and
   uncertainties are in the SAMPLES header. Each region's samples start at
   its latest start in the error budget. A target is refused if its
   post-processing is for another chain length, did not finish cleanly, or
   left small groups without weights (step 6): a missing weight never counts
   as zero.
   Each release is checked against the samples it was drawn from
   (``results/release_checks/tess<TIC>.pdf``, not public): its CDF of each
   parameter, and its fraction of samples below each reviewed quantile
   minus the level, against the convergence limit. The release is refused if
   it is further from those samples at a reviewed quantile than its own
   sampling noise allows (5 sigma).

TODO:
If the system you're running on can't compile batman due to not having OpenMP, clone the batman repository and edit setup.py->compiler_has_openmp() to return false. pip3 install . in
that directory instead of running pip3 install batman-package. Don't forget to leave the batman directory before trying to check if you can successfully import batman.
