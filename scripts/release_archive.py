"""
Archive the release files in zips of 100 and upload them to Zenodo (TEC-160).

A Zenodo record holds at most 100 files, so the release files of finished
targets go into zips (batches) of ``config.batch_size`` files, each uploaded
to the draft of the Zenodo record as soon as it is made. Publishing the
record is done by hand on Zenodo, never here.

Which target is in which batch is recorded in the database when the batch is
made and never changes afterwards: new targets only ever make new batches. A
release file that changed after it went into a batch (possible only by hand,
since nothing in the normal flow takes a target back from finished) is
reported; its batch is not rebuilt (TEC-160).

The tables are defined here rather than in the BUI's data model, so that only
the machine making releases creates them.
"""

import hashlib
from os import path, rename
import zipfile
import zlib

import requests
from sqlalchemy import ForeignKey, func, inspect, select
from sqlalchemy.orm import Mapped, mapped_column

from bui.db_interface import db_engine, Session
from bui.select_ticids.data_model import (
    SelectTICIDBase,
    get_ticid_select_tables,
    status_values,
)


class ReleaseBatch(SelectTICIDBase):  # pylint: disable=too-few-public-methods
    """One zip of release files (``id`` is the batch number, from 0)."""

    __tablename__ = "release_batches"

    md5: Mapped[str] = mapped_column(
        nullable=False,
        doc="The MD5 checksum of the zip (the checksum Zenodo reports).",
    )
    uploaded: Mapped[bool] = mapped_column(
        nullable=False,
        doc="Whether the zip is in the Zenodo draft with this checksum.",
    )


class ReleaseBatchMember(
    SelectTICIDBase
):  # pylint: disable=too-few-public-methods
    """One target's release file in a batch (``id`` is the TIC)."""

    __tablename__ = "release_batch_members"

    batch: Mapped[int] = mapped_column(
        ForeignKey(f"{ReleaseBatch.__tablename__}.id"),
        nullable=False,
        doc="The batch holding the release file.",
    )
    sha256: Mapped[str] = mapped_column(
        nullable=False,
        doc="The SHA-256 checksum of the release file when it was zipped.",
    )


for _table in (ReleaseBatch, ReleaseBatchMember):
    if not inspect(db_engine).has_table(_table.__tablename__):
        _table.__table__.create(db_engine)


class ZenodoDraft:
    """The draft of a Zenodo record, through Zenodo's deposit REST API."""

    def __init__(self, record, token_fname, api_url="https://zenodo.org/api"):
        """
        Prepare to work on the draft of the given record.

        Args:
            record(int):    The id of the record whose draft to add files to
                (a "deposition" in Zenodo's deposit API).

            token_fname(str):    A file holding a Zenodo API token allowed to
                write depositions (scope deposit:write).

            api_url(str):    Zenodo's REST API.
        """

        with open(
            path.expanduser(token_fname), "r", encoding="ascii"
        ) as token_file:
            token = token_file.read().strip()
        self._session = requests.Session()
        self._session.headers["Authorization"] = f"Bearer {token}"
        self._url = f"{api_url}/deposit/depositions/{record}"

    def get_files(self):
        """Return the MD5 checksum of each file in the draft, by file name."""

        response = self._session.get(f"{self._url}/files", timeout=60)
        response.raise_for_status()
        return {
            entry["filename"]: entry["checksum"] for entry in response.json()
        }

    def upload(self, fname, timeout=(60, 600)):
        """
        Upload a file to the draft, streamed in one request.

        Args:
            fname(str):    The file to upload, under its own name.

            timeout((float, float)):    Seconds to wait for the connection,
                and for Zenodo's answer once the file is sent.

        Returns:
            str:    The MD5 checksum Zenodo computed for the uploaded file.
        """

        response = self._session.get(self._url, timeout=timeout[0])
        response.raise_for_status()
        bucket = response.json()["links"]["bucket"]
        with open(fname, "rb") as upload_file:
            response = self._session.put(
                f"{bucket}/{path.basename(fname)}",
                data=upload_file,
                timeout=timeout,
            )
        response.raise_for_status()
        return response.json()["checksum"].removeprefix("md5:")


def get_md5(fname):
    """Return the MD5 checksum of a file."""

    with open(fname, "rb") as opened:
        return hashlib.file_digest(opened, "md5").hexdigest()


def copy_into_zip(source_fname, archive, chunk_size=1 << 24):
    """
    Add a file to an open zip under its own name, compressed.

    Args:
        source_fname(str):    The file to add.

        archive(zipfile.ZipFile):    The zip, open for writing.

        chunk_size(int):    How many bytes to copy at a time.

    Returns:
        (str, int):    The SHA-256 checksum of the file and its CRC-32 (as the
        zip stores it), of the bytes copied.
    """

    member = zipfile.ZipInfo.from_file(
        source_fname, path.basename(source_fname)
    )
    member.compress_type = zipfile.ZIP_DEFLATED
    digest = hashlib.sha256()
    crc = 0
    with open(source_fname, "rb") as source, archive.open(
        member, "w"
    ) as destination:
        while chunk := source.read(chunk_size):
            digest.update(chunk)
            crc = zlib.crc32(chunk, crc)
            destination.write(chunk)
    return digest.hexdigest(), crc


def get_file_checksums(fname, chunk_size=1 << 24):
    """Return a file's SHA-256 checksum and its CRC-32 (as a zip stores it)."""

    digest = hashlib.sha256()
    crc = 0
    with open(fname, "rb") as opened:
        while chunk := opened.read(chunk_size):
            digest.update(chunk)
            crc = zlib.crc32(chunk, crc)
    return digest.hexdigest(), crc


def get_unbatched(config):
    """
    Return the finished targets whose release files are in no batch.

    Args:
        config:    The command line configuration (``review_table`` and
            ``release_fname_pattern``).

    Returns:
        [int]:    The targets with status finished (9) not yet in a batch, by
        TIC ID.

    Raises:
        FileNotFoundError:    If such a target has no release file.
    """

    # This is actually a class
    # pylint: disable=invalid-name
    SelectTable = get_ticid_select_tables(config.review_table, must_exist=True)[
        0
    ]
    # pylint: enable=invalid-name
    with Session.begin() as db_session:  # pylint: disable=no-member
        finished = db_session.scalars(
            select(SelectTable.id)
            .where(SelectTable.status == status_values["finished"])
            .order_by(SelectTable.id)
        ).all()
        batched = set(db_session.scalars(select(ReleaseBatchMember.id)).all())
    unbatched = [tic_id for tic_id in finished if tic_id not in batched]
    missing = [
        tic_id
        for tic_id in unbatched
        if not path.exists(config.release_fname_pattern.format(tic_id=tic_id))
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} finished targets have no release file: "
            + " ".join(str(tic_id) for tic_id in missing)
        )
    return unbatched


def get_next_batch():
    """Return the number of the next batch to make."""

    with Session.begin() as db_session:  # pylint: disable=no-member
        last = db_session.scalar(
            select(func.max(ReleaseBatch.id))  # pylint: disable=not-callable
        )
    return 0 if last is None else last + 1


def record_batch(batch, checksums, batch_fname):
    """
    Record a batch, not yet uploaded, and its members in the database.

    Args:
        batch(int):    The batch's number.

        checksums(dict):    The SHA-256 checksum of each member's release
            file, by TIC.

        batch_fname(str):    The batch's zip.
    """

    with Session.begin() as db_session:  # pylint: disable=no-member
        db_session.add(
            ReleaseBatch(id=batch, md5=get_md5(batch_fname), uploaded=False)
        )
        db_session.flush()
        db_session.add_all(
            ReleaseBatchMember(id=tic_id, batch=batch, sha256=sha256)
            for tic_id, sha256 in checksums.items()
        )


def make_batch(tic_ids, config):
    """
    Zip the given targets' release files as the next batch and record it.

    The zip is written under a temporary name, renamed once complete, and
    recorded after that: an interrupted run leaves no record, and the next run
    makes the same batch again.

    Args:
        tic_ids([int]):    The targets whose release files to zip.

        config:    The command line configuration (``release_fname_pattern``
            and ``batch_fname_pattern``).

    Returns:
        str:    The batch's zip.
    """

    batch = get_next_batch()
    batch_fname = config.batch_fname_pattern.format(batch=batch)
    temp_fname = batch_fname + ".part"
    checksums = {}
    with zipfile.ZipFile(temp_fname, "w") as archive:
        for tic_id in tic_ids:
            checksums[tic_id] = copy_into_zip(
                config.release_fname_pattern.format(tic_id=tic_id), archive
            )[0]
    rename(temp_fname, batch_fname)
    record_batch(batch, checksums, batch_fname)
    print(
        f"Batch {batch}: zipped {len(tic_ids)} release files into "
        f"{batch_fname!r}."
    )
    return batch_fname


def record_existing_batch(batch_fname, config):
    """
    Record a zip of release files made outside this script as the next batch.

    For the batch made by hand before this script made them (release000.zip,
    uploaded 2026-12-07). Its members must be the release files of finished
    targets in no batch, unchanged since they were zipped (their CRC-32 is the
    zip's).

    Args:
        batch_fname(str):    The zip: the next batch's file name.

        config:    The command line configuration.

    Raises:
        ValueError:    If the zip is not the next batch's file, or a member is
            not the release file of a finished target in no batch, or changed
            since it was zipped.
    """

    batch = get_next_batch()
    expected_fname = config.batch_fname_pattern.format(batch=batch)
    if path.realpath(batch_fname) != path.realpath(expected_fname):
        raise ValueError(
            f"{batch_fname!r} is not the next batch's file {expected_fname!r}."
        )
    by_name = {
        path.basename(
            config.release_fname_pattern.format(tic_id=tic_id)
        ): tic_id
        for tic_id in get_unbatched(config)
    }
    checksums = {}
    with zipfile.ZipFile(batch_fname) as archive:
        for member in archive.infolist():
            if member.filename not in by_name:
                raise ValueError(
                    f"{member.filename!r} in {batch_fname!r} is not the "
                    "release file of a finished target in no batch."
                )
            tic_id = by_name[member.filename]
            sha256, crc = get_file_checksums(
                config.release_fname_pattern.format(tic_id=tic_id)
            )
            if crc != member.CRC:
                raise ValueError(
                    f"The release file of TIC {tic_id} changed since it was "
                    f"zipped into {batch_fname!r}."
                )
            checksums[tic_id] = sha256
    record_batch(batch, checksums, batch_fname)
    print(
        f"Batch {batch}: recorded {len(checksums)} release files zipped in "
        f"{batch_fname!r}."
    )


def report_changed_files(config):
    """
    Report the batched release files that changed since they were zipped.

    Only a release file newer than its batch's zip (or whose zip is gone) is
    checked against its recorded checksum: the others cannot have changed.

    Args:
        config:    The command line configuration.

    Returns:
        [int]:    The targets whose release files changed or are missing.
    """

    with Session.begin() as db_session:  # pylint: disable=no-member
        members = db_session.execute(
            select(
                ReleaseBatchMember.id,
                ReleaseBatchMember.batch,
                ReleaseBatchMember.sha256,
            ).order_by(ReleaseBatchMember.id)
        ).all()
    changed = []
    for tic_id, batch, sha256 in members:
        release_fname = config.release_fname_pattern.format(tic_id=tic_id)
        batch_fname = config.batch_fname_pattern.format(batch=batch)
        if not path.exists(release_fname):
            changed.append(tic_id)
            continue
        if path.exists(batch_fname) and path.getmtime(
            release_fname
        ) <= path.getmtime(batch_fname):
            continue
        if get_file_checksums(release_fname)[0] != sha256:
            changed.append(tic_id)
    if changed:
        print(
            f"WARNING: {len(changed)} release files changed or are missing "
            "since they were zipped (their batches are not rebuilt): "
            + " ".join(str(tic_id) for tic_id in changed)
        )
    return changed


def upload_batches(config):
    """
    Upload the batches not yet uploaded to the Zenodo draft.

    A batch already in the draft with the recorded checksum (e.g. uploaded by
    hand, or by a run interrupted before recording it) is only marked
    uploaded.

    Args:
        config:    The command line configuration (``batch_fname_pattern``,
            ``zenodo_record`` and ``zenodo_token_file``).

    Raises:
        RuntimeError:    If the draft has a batch's zip with another checksum,
            or Zenodo computed another checksum for an uploaded zip.
    """

    with Session.begin() as db_session:  # pylint: disable=no-member
        pending = db_session.execute(
            select(ReleaseBatch.id, ReleaseBatch.md5)
            .where(ReleaseBatch.uploaded.is_(False))
            .order_by(ReleaseBatch.id)
        ).all()
    if not pending:
        return
    draft = ZenodoDraft(config.zenodo_record, config.zenodo_token_file)
    in_draft = draft.get_files()
    for batch, md5 in pending:
        batch_fname = config.batch_fname_pattern.format(batch=batch)
        name = path.basename(batch_fname)
        if name in in_draft:
            if in_draft[name] != md5:
                raise RuntimeError(
                    f"The Zenodo draft has {name} with MD5 {in_draft[name]}, "
                    f"not the recorded {md5}."
                )
            print(f"Batch {batch}: {name} is already in the Zenodo draft.")
        else:
            uploaded_md5 = draft.upload(batch_fname)
            if uploaded_md5 != md5:
                raise RuntimeError(
                    f"Zenodo computed MD5 {uploaded_md5} for the uploaded "
                    f"{name}, not {md5}: delete it from the draft and run "
                    "again."
                )
            print(f"Batch {batch}: uploaded {name} to the Zenodo draft.")
        with Session.begin() as db_session:  # pylint: disable=no-member
            db_session.get(ReleaseBatch, batch).uploaded = True


def archive_releases(config):
    """
    Zip the release files of finished targets in batches and upload them.

    First records ``config.record_batch`` if given, reports release files
    changed since they were zipped and uploads the batches an earlier run
    failed to upload. Then, while at least ``config.batch_size`` finished
    targets are in no batch, makes a batch of the first of them by TIC ID and
    uploads it; with ``config.partial_batch`` the rest go in one more, smaller
    batch.

    Args:
        config:    The command line configuration.
    """

    if config.record_batch is not None:
        record_existing_batch(config.record_batch, config)
    report_changed_files(config)
    upload_batches(config)
    unbatched = get_unbatched(config)
    while len(unbatched) >= config.batch_size or (
        config.partial_batch and unbatched
    ):
        make_batch(unbatched[: config.batch_size], config)
        upload_batches(config)
        unbatched = unbatched[config.batch_size :]
    print(f"{len(unbatched)} release files wait for a batch.")
