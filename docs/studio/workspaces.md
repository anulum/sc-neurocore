<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->

# Workspaces, revisions and recovery

A Studio workspace is an append-only list of revisions. Saving adds one; it
never rewrites one. Schema `studio.workspace.v1`.

Four failures this replaces, each reproduced against the store as it stood
before the replacement was written:

| Failure | What happened | What happens now |
|---|---|---|
| Lost update | Two editors loaded the same workspace and both saved. The second save replaced the first, with nothing to notice it by | A save states the revision it was made from; a save from a stale revision is refused with HTTP 409 |
| Unrecoverable delete | `delete_project` removed the file | Deletion moves the workspace to a trash it can be restored from |
| Torn write | A save truncated the live file and wrote into it. Under a real `RLIMIT_FSIZE` refusal a 156-byte workspace became 65,536 bytes of unterminated JSON, and loading it raised | A revision is written to a sibling temporary file, `fsync`ed and `os.replace`d into place; a failure leaves the previous revision untouched |
| Lost update through the check | Two savers read the same head between them, both computed revision 1, both were acknowledged with different digests, and one payload was overwritten | Reading the head and writing the revision happen while the workspace is held against every other writer, in this process and in others |

## Simulation settings in a revision

Saving a project keeps its simulation frequency in hertz, explicit seed (or
the absence of one), and replay/fresh trial selection alongside the model or
equations, parameters, initial state, timestep, duration and current protocol.
Opening that revision restores these settings together, including when the
editor has since been used for another experiment. A replay repeats the saved
seed; a fresh trial still asks the runtime to draw a new seed. Saving the
fresh-trial selection does not turn it into a repeat of an earlier draw. Keep
the exported replay pack when you need to reproduce that particular draw.

Before **Save project** or **Save session** writes anything, the editor checks
that it can read back the frequency, seed and trial. Leave the seed empty or
enter a whole number from 0 through 9223372036854775807. If a setting is
invalid, the editor explains the problem and keeps your edits. The previous
revision and browser sessions stay intact. Correct the field and save again.

An older editor could save a fractional seed. Studio leaves such a revision
untouched and refuses to open it. For a project, list the revisions with
`GET /api/projects/{name}/revisions` and read an earlier one with
`GET /api/project/load/{name}?revision=N`. Check the settings before saving
a copy under an unused name. A browser session has no revision history.

Older revisions without these three fields open with the historical defaults:
10 Hz, no explicit seed, and replay. They do not inherit the editor's current
values. Settings that an older build never saved cannot be recovered from that
revision. An explicitly invalid frequency, seed or trial mode refuses the load
and leaves the current experiment unchanged rather than silently replacing it.

The seed editor and saved JSON retain every integer from 0 through
9223372036854775807 exactly, including values beyond JavaScript's safe integer
range. The same digits reach requests, local session caches, evidence and
replay-pack exports as numeric JSON tokens. Model-specific limits still apply:
a large seed accepted for diffusion noise can be refused by a model with a
smaller generator state. Graph requests retain their 32-bit seed limit.
Browsers without exact integer JSON support refuse large seeds explicitly.

## On disk

```text
<projects root>/
  <name>/
    head.json          which revision is current
    revisions/1.json   immutable
    revisions/2.json   immutable
  .trash/
    <name>.<ms>-<random>/   a deleted workspace, restorable
  .locks/
    <name>.lock.sqlite3   holds the workspace while one writer works on it
    <name>.legacy-retired prevents re-adoption of a deleted legacy workspace
```

Only a file named as Studio writes it is a revision: a positive number without a
leading zero, then `.json`. A copy with another name, such as `02.json`, is left
alone. The list does not count it, the history does not show it and it takes no
revision number.

A revision states its project and its number, and both must be those of its place.
A revision copied over another one, or taken from another project, is treated like
one that cannot be read: opening it, exporting it, forking it and commenting on it
are refused, and the revisions beside it stay available. To copy a project, fork
it or export and import it, and do not copy its directory. A project file from
before revisions states no number and is read where it lies.

A project that does not open is refused with HTTP 422 and the reason: a damaged
file, a revision of another place, a damaged record of the current revision, or a
project that a later release wrote, which asks for an upgrade of the package.
The answer holds no path and nothing of what is stored:

```json
{
  "detail": {
    "error": "workspace_unreadable",
    "reason": "revision 2 cannot be opened: the workspace revision is not valid JSON (Expecting ',' delimiter). Nothing was changed."
  }
}
```

`os.replace` is atomic on POSIX: a reader sees the old bytes or the new ones,
never half of either. The directory is `fsync`ed after the rename, so the
rename itself survives a power loss.

Trash tokens are opaque; the random suffix keeps two deletions under an equal
clock reading separate. Older `<name>.<ms>` tokens remain readable and restorable.
Deletion of an adopted workspace preserves the original flat JSON file and first
writes a durable retirement marker in `.locks/`. Reads cannot resurrect that
older copy after deletion or restart. Restore uses the saved revision directory,
not the flat migration source. Include `.locks/` in workspace backups. Rolling
back to a version without retirement-marker support can re-adopt deleted legacy
files; restore or archive those migration sources before such a rollback.

A revision document is also a valid project payload — it carries `name`,
`saved_at`, `version` and `state` — so the evidence bundle reads a revision
directly rather than a second copy that could disagree with it.

The project list stays available when one current revision cannot be opened.
The API gives that workspace an empty revision and save time. If the head
file is unreadable, the entry is visible only to a local caller or an
administrator. An authorised caller can still open an intact earlier
revision by number.

The list holds no workspace and writes nothing. It reads the head and the
revisions as they are stored, so a project that another writer holds appears
with its current revision, and the list does not wait for that writer. A file
or directory whose name the API cannot address is left out.

Saving, loading, the history and the comments name a state by the same digest,
`state_sha256`. Equal digests mean equal states, also in two projects. *Added
2026-12-23:* in releases up to 4.3.0 a save answered with another digest of the same
state, computed from another text form, so it did not match the history.

The history of `GET /api/projects/{name}/revisions` holds the revisions that the
list counts. One that cannot be read is missing from both and hides no other
revision. A save time that is not a finite number is reported as empty in both.
The history reports `state_sha256` as `null` for a state that cannot be opened
unchanged. Studio checks the state before formatting it for the digest.
A pre-revision project without a usable save time gets the time at which it is
first opened.

A name under which nothing is stored has no history: the answer is HTTP 404 for
every account, as it is for loading. An empty history means that the project is
stored and none of its revisions can be read.

## Values that JSON cannot carry

JSON has no infinity. A number such as `1e400` in a stored revision would reach
the editor as an empty field, and an export would hand on the empty field. Text
that is not valid Unicode, and data nested more than 255 levels deep counted from
the revision, cannot be answered at all. Studio refuses such a value on every way
in and out: saving, importing, opening, exporting and forking. The answer is
HTTP 422 and names the place of the value:

```json
{
  "detail": {
    "error": "workspace_value_not_portable",
    "field": "state.gain",
    "reason": "state.gain holds a number that JSON cannot express. It would not arrive unchanged, so nothing was opened, copied or saved."
  }
}
```

The stored revision stays as it is and in the history, and the revisions beside it
can be opened. When recovering an interrupted conversion of an old project, Studio
leaves both files in place if either cannot be opened unchanged. A matching pair
alone cannot make that revision current. To use it again, repair the value in a
copy of its file and import that copy as a new project.

## One writer at a time

Refusing a stale save is only a refusal if reading the head and writing the
next revision happen together. Every operation that writes a workspace — save,
fork, import, delete, restore, and the adoption of a pre-revision file — holds
that workspace for as long as it needs it, and so does every read a writer
depends on.

The exclusion is a SQLite `BEGIN IMMEDIATE` on a small database of its own, one
per workspace, which is the primitive the job ledger already relies on for
single-host serialisation:

- it is enforced by the operating system, so **two server processes** over one
  project root exclude each other, not only two threads of one process;
- it is released when the connection closes **and when the process dies**, so a
  crashed or killed worker cannot leave a workspace permanently locked;
- the wait is **bounded**. A writer that cannot take the workspace within the
  wait is answered `503` with `error: workspace_busy` and writes nothing, so
  the same request can simply be retried; a request thread is never blocked
  indefinitely by another writer. A lock that cannot be written, on a full disk
  or in a folder of another account, is answered `503` with
  `error: workspace_lock_unavailable` at once; a retry helps only after that is
  repaired.

The lock databases live in `.locks/` beside the workspaces rather than inside
one, because deleting a workspace moves its directory into the trash: a lock
kept inside would vanish underneath the writer holding it.

A revision number is never reused. A writer that died between writing its
revision file and writing the head leaves a revision the head does not point
at; the next save numbers itself above the highest revision on disk rather than
above the head, so that stored state is never written over. It stays readable
through `GET /api/project/load/{name}?revision=N` and appears in the history.
When it was the first save of a new project that died, the owner was not recorded
yet. A local caller sees the project in the list without a current revision, and
the next save under the name continues above it. An account does not see it, and
every further save under the name is refused with HTTP 403, also for the account
that made the first one; see
[When the head of a project is lost](#when-the-head-of-a-project-is-lost).

Keep the project root on a local filesystem on the machine running Studio.
Processes on that host use SQLite file locks to coordinate saves. On network
mounts such as NFS, SMB or SSHFS, locking behaviour depends on the filesystem
and mount configuration. Remote users should access the projects through the
same Studio server. See [SQLite's network filesystem guidance](https://www.sqlite.org/useovernet.html).

## Saving against a revision

`POST /api/project/save` takes `expected_revision`: the revision the caller
loaded and edited.

- **A number** — save on top of that revision. If the workspace has moved on,
  the save is refused.
- **Omitted or `null`** — a claim that the workspace is new. Over an existing
  workspace this is also a conflict, because the caller did not know it was
  there.

A refusal is HTTP 409 with the revision that is actually current:

```json
{
  "detail": {
    "actual_revision": 2,
    "error": "workspace_conflict",
    "expected_revision": 1,
    "reason": "the workspace moved to revision 2 while you were editing revision 1; reload and reapply your change."
  }
}
```

Two other cases have a sentence of their own in `reason`. When the request asked
for a new project, `expected_revision` is `null`, and the sentence says that a
project with this name exists. This holds for a fork, a branch and an import, too.
When no project has the name, `actual_revision` is 0, and the sentence says so.

The conflict is translated once, in the Studio API error boundary, because
`WorkspaceConflict` is a `ValueError`: a route that forgot it would report
"invalid input" for a save that was perfectly valid and merely arrived second.

### Which project a name holds

A project can be deleted and another one saved under its name. Both begin at
revision 1, so the number alone does not show that a view was opened on the first
one. Saving, loading, listing, forking, importing, branching and restoring
therefore answer with a `project_id`, and so do the history and the comments of a
project. State it in a later request that changes the project or copies from it:

| Request | Where `project_id` goes |
|---|---|
| `POST /api/project/save` | request body |
| `POST /api/project/{name}/revisions/{revision}/comments` | request body |
| `POST /api/project/{name}/branch-refused-edit` | request body |
| `POST /api/project/{name}/fork` | request body |
| `POST /api/project/{name}/datasets` | request body |
| `POST /api/studio/evidence/bundle` | request body, beside `project_name` |
| `DELETE /api/project/{name}` | query parameter |
| `GET /api/projects/{name}/export` | query parameter |
| `GET /api/projects/{name}/datasets` | query parameter |

When the name belongs to another project by then, the request is refused with HTTP
409. Nothing is changed or copied:

```json
{
  "detail": {
    "error": "workspace_replaced",
    "reason": "this name no longer holds the project that was opened; save the work under another name, or open the project again. Nothing was changed."
  }
}
```

When no project has the name any more, a save is refused in the same way, and the
other requests receive HTTP 404. A request that does not state the `project_id`, or
states `null`, is judged by the name and the revision number, as before.

Some requests do not take a `project_id`. The answers to loading, the history and the
comments name their project, so the caller can compare it. A restore names one deleted
project by its token. An import writes only to a name that is free, and its document
comes from the caller. The recording of a dataset is chosen by a digest of its content.

The `project_id` is the SHA-256 digest of the oldest stored revision file: the bytes
of the lowest number in `revisions/`, whether Studio can read that revision or not.
Nothing is stored for it, so older projects and projects saved by release 4.3.0 have
one too, and a project that is restored from the trash or a backup keeps its own.
Three consequences follow:

- If the oldest file is repaired or removed, the project has another `project_id`.
  Open views are refused once and must open the project again.
- If the system cannot read the oldest file, the `project_id` is `null` and every
  stated one is refused.
- A project from before revisions is listed with `null` until it is first opened.

Two projects of one name share a `project_id` only if their first revisions are equal
to the last byte, including the time of the save.

### In the editor

The Studio frontend carries the revision it loaded or last wrote and sends it
with every save. It does **not** adopt the revision a conflict reports —
saving again with the state it still holds is exactly the lost update the
conflict prevents. Keep the refused edit before reloading the page.

Opening a project replaces the work on the page. If you edit the work, or choose
another model, template, preset or source, while the project is still loading,
the project is not opened: your work, its undo history and the project it belongs
to stay as they are, and the page says so. Open the project again to replace the
work.

It carries the project as well as the revision. When another tab or person has
deleted the project and saved another one under its name, a save, a comment, a
deletion or the import of a recording from the old view is refused, and the
other project stays as it is. Its recordings are not listed there either, and
its evidence is not exported in place of yours.
Your work and an unsent comment stay on the page: save the work under another
name, or open the project again to see what has the name now. **Review** does
not show the discussion of the other project under yours.

If you save under one name and then under another before the first save has been
answered, the page stays with the project you saved last, whichever answer
arrives first. Both projects are saved.

## Keeping the edit that was refused

When another writer saves first, **Keep refused edit** saves the exact workspace
you submitted, even if you have since edited the equation or opened another
project in the same tab. The form identifies the original project and base
revision. Leave **Branch name (optional)** empty to let Studio name the branch,
or enter an unused name. If the name is taken, enter another and try again.
If the original project was deleted or replaced meanwhile, there is nothing to
branch from: enter a name, and the edit is saved as a project of its own.
When the project was gone already before you saved, there is no form: your work
stays in the editor, and **Save project** with a new name keeps it.
When you save the same work again and that is refused as well, the form is for
the later submission and starts without a name. If you opened another project in
between, both edits stay, each with a form of its own, numbered in the order
they were submitted. Saving other work under the project's name does not take
them away; they stay until you keep them or choose **Discard refused edit**. They
are held in this tab only: wait for **Kept as** before reloading or closing it.
If the editor asks you to correct a draft while a previous save is in flight,
that correction applies to the work on screen. **Keep refused edit** still
saves the earlier submission. Correct the draft and use **Save project** to
save the changes you made since then.
Refresh the project list to reopen the recovered edit at revision 1 and compare
it with the original.

If you want the changes currently visible in the editor, or your installation
only offers **Save project**, save a copy before changing the editor again.

1. Open **Save project** again. Under **Project name**, enter an unused name
   and choose **Save**. If that name is already taken, choose another.
2. Wait for the save confirmation. The copy starts at revision 1 and contains
   the workspace as it appeared in the editor when you saved the copy.
3. Refresh the project list. You can now open the original to compare the
   other editor's revision with your saved copy. If you want the original to
   include both changes, open its latest revision, apply the changes you want
   to keep and save a new revision.

Saving under a new name creates a separate project with its own history.
For an API client that retained the state of the refused request, the branch
endpoint checks that the source revision exists before creating the branch.

`POST /api/project/{name}/branch-refused-edit` stores the refused state as the
first revision of its own workspace, named for what it diverged from —
`column (from revision 1)`; the end of a long name is left out. Both edits then
exist as revisions and either can be loaded, exported or compared; nothing merges them automatically, because a
merge of two Studio states is a scientific judgement and not a textual one.

It refuses a `base_revision` that does not exist — an edit that diverged from
nothing is not a divergence — and it never overwrites an existing workspace, so
a second conflict cannot bury the first branch.

A `503` is a different answer and the editor says so differently: nothing was
written, no other editor's work is at stake, and the same save can simply be
sent again. Treating it like a conflict would push a user into reloading and
reapplying work that never conflicted with anything.

```json
{
  "detail": {
    "error": "workspace_busy",
    "name": "shared",
    "reason": "another writer held workspace 'shared' for longer than 10.0 seconds; nothing was written, so the same save can be retried.",
    "timeout_seconds": 10.0
  }
}
```

## History, forks and transfer

| Route | What it does |
|---|---|
| `GET /api/projects/{name}/revisions` | Every revision, oldest first, with its parent and state digest |
| `GET /api/project/load/{name}?revision=N` | One revision as it was written; no later save can have altered it |
| `POST /api/project/{name}/fork` (`new_name`, optional `revision`) | Copies one revision into a new workspace at revision 1, leaving the source alone |
| `GET /api/projects/{name}/export` | A self-contained transfer document |
| `POST /api/project/import` (`name`, `document`) | Creates a workspace from one; a document that is no workspace is refused with HTTP 422 and `workspace_unreadable` |

Forking or importing onto a name that is already in use is refused, not
merged.

The history, the comments, the datasets and the export of a project are read
below `/api/projects/{name}`. Up to release 4.3.0 they were only below
`/api/project/{name}`, where they still answer. For a project called `load` those
addresses mean something else: `GET /api/project/load/export` opens the project
called `export`.

## Reviewing a revision

A comment is made on one saved revision, never on a workspace in general:
`POST /api/project/{name}/revisions/{revision}/comments` with a `body` (1 to
4000 characters) and, for a reply, `reply_to` — a comment on the same
revision. The author is the request's authenticated principal, or `local` in
the single-user lab profile. The comment records the revision number and the
digest of that revision's state, and is appended to `review.jsonl` beside the
revisions; comments are never rewritten.

`GET /api/projects/{name}/comments` (optionally `?revision=N`) lists them, each
checked against its revision as it is read: `revision_status` is `matches`,
`changed` when the revision's state no longer has the digest it was reviewed
at, or `missing` when the revision is gone — so a comment is never shown as if
it applied to something else. The **Review** view shows the comments on the
revision the editor opened or last saved, threads replies under the comment
they answer, and adds comments and replies. It offers no reply to a comment whose
revision does not match, and lists a record that belongs to no thread apart, as
damage.

An empty or oversized comment, invalid UTF-8 text, invalid project name or
reply to another revision receives HTTP 422 with the refusal's explanation.
No save changes a stored revision, but its file can be repaired or replaced by hand.
A reply to a comment on the former state is then refused with HTTP 409 and
`workspace_review_state_changed`, so a thread is about one state. A new comment is
possible.

A comment is also meant for the state that its author has open. Loading a project
answers with the digest `state_sha256` of that state, and so do a save and, for each
revision, the history. State it with a comment: if the file of the revision was changed
since then, the comment is refused in the same way, the first one as well as a later one,
and nothing is added. A comment without the digest is stored for the state that is there.

The answer to a comment can be lost on its way after the comment was stored. To be able
to send it again, state a `submission_key` with the first request: 16 to 64 letters,
digits and hyphens, for example a UUID, chosen anew for each comment. A request with the
same key, revision, text and `reply_to` from the same account then answers with the
stored comment and adds nothing. With the key of another comment it is refused with HTTP
422, and with a new key the same text is stored a second time. The key is kept in
`review.jsonl` and appears in no answer.

A missing workspace or requested revision receives HTTP 404. A writer that cannot
acquire the workspace lock receives the retryable `workspace_busy` HTTP 503 response.

Studio reads all comments of a project before it shows them or adds one. Each line
of `review.jsonl` must hold a complete comment with an id of its own, and a reply
must answer an earlier comment on the same revision. If a line does not, listing
and commenting are refused with HTTP 500, which names the place:

```json
{
  "detail": {
    "error": "workspace_review_damaged",
    "reason": "line 3 of review.jsonl answers no earlier comment on its revision. No comment was shown or added, and the file is unchanged."
  }
}
```

Repair that line or restore the file from a backup; the other comments are intact.
A last line that is complete but lacks its line feed is not damage: the next comment
starts on a line of its own. If the disk refuses a new comment, the file stays as it
was.

If a revision that a comment is about cannot be read, the comments are intact and
the revision can be repaired. Listing and commenting are then refused with HTTP 422
and the number of the revision, as opening it is.

Library callers can distinguish `WorkspaceReviewRefused` and
`ProjectNameRefused` (both `ValueError` subclasses), `WorkspaceReviewMissing`
(`KeyError`) and `WorkspaceReviewStorageError` (`RuntimeError`), of which
`WorkspaceReviewedRevisionUnreadable` is the case of a revision. Stored text, decoder
and filesystem diagnostics remain internal.

## Deleting and restoring

`DELETE /api/project/{name}` moves the workspace, with its whole history, into
the trash and returns `recoverable: true`. `GET /api/project/deleted` lists
what is waiting, newest first, each with a `token`, the time of the deletion, the
current `revision` and its `saved_at`, and the `project_id`, so that two deleted
projects of one name can be told apart. `POST /api/project/restore`
takes the token and brings the workspace back under its original name with
every revision it had.

Restoring onto a name that is live again is refused. Overwriting a live
workspace is the loss this store exists to prevent, and a refusal leaves both
the live workspace and the trashed one intact.
A project that was saved before revisions existed has its name too, also when
nobody has opened it since. The refusal is HTTP 409:

```json
{
  "detail": {
    "actual_revision": 2,
    "error": "workspace_name_taken",
    "expected_revision": null,
    "reason": "the name of the deleted project is in use. Nothing was changed: the deleted project stays in the trash, and what has the name stays as it is. To restore the deleted project, first delete the project that has its name now; that one can be restored later, too."
  }
}
```

`actual_revision` is the highest stored revision of the live project, or 0 when it
has none yet. Library callers receive `WorkspaceNameTaken`, a `WorkspaceConflict`.

The Studio projects panel shows the trash under **Deleted (restorable)** with a
restore action per entry, so recovery does not require an API call. Each entry
has the time of its deletion. Projects of one name that were deleted within one
second are numbered, the last one deleted first. When the service refuses to restore a
project, the panel says why and reads both lists again, so that the project that has the
name now is among the projects.

Nothing leaves the trash on its own. Retention is an operator decision: remove
a trashed directory to purge it, and it is gone.

## Reading a stored workspace

A workspace written by a **newer** schema is refused rather than downgraded —
dropping fields a future build added would lose a user's work quietly. Upgrade
the package instead.

## Workspaces saved before revisions existed

The previous store kept one flat `<name>.json` per workspace in the project
root. Those files are adopted on first access: the document becomes revision 1
(marked `adopted_from: studio.project-save.v0`) and the flat file is **left on
disk untouched** — an adoption that writes is reversible by deleting the
workspace directory, one that deleted would not be. Adoption is idempotent and
happens on read, save, delete and history alike. The project list writes
nothing: it shows such a file as the revision 1 that its first opening makes of
it, so nothing an existing installation saved goes missing.

The first save after an adoption states revision 1, like any other save. Saving
without stating it is refused, as it is for any existing workspace.

A file is adopted only when no revision of its name is stored. An adoption that
stopped before it wrote the head is finished when the stored revision 1 is the one
made of that file. Anything else that is stored stays as it is.

## When the head of a project is lost

A project can lose its `head.json`, for example when a backup is restored in part.
Studio then does not know which revision was current and does not choose one. If a
pre-revision file of the same name lies beside the project, that file is not put
in the place of a revision either.

The list shows the project without a current revision, with the number of the
revisions it holds. Because the owner was recorded in the head, only a local
caller or an administrator sees it. To every other account the project does not
exist, and a save, a copy or an import under its name is refused with HTTP 403,
because it would make that account the owner of the stored work. This holds for
the former owner as well: nothing that is stored tells who it was.

A local caller or an administrator who opens the project without a revision number,
or saves it beside a pre-revision file, is refused with HTTP 409:

```json
{
  "detail": {
    "error": "workspace_recovery_needed",
    "reason": "the workspace holds stored revisions (2) but no record of which one is current; open a revision by its number and save it under another name. Nothing was changed.",
    "revisions": [1, 2]
  }
}
```

To recover the work, open the history with
`GET /api/projects/{name}/revisions`, then copy the revision you want with
`POST /api/project/{name}/fork` and its `revision`, or restore `head.json` from
the backup. The stored revisions and the pre-revision file stay as they were.

`head.json` from the backup also gives the project back to its owner. Without a
backup an administrator returns the work to an account in three steps:

1. The administrator exports the revision with
   `GET /api/projects/{name}/export?revision=N`.
2. The administrator deletes the project, which frees the name. The project goes to
   the trash with its comments and its attached recordings.
3. The account imports the exported document with `POST /api/project/import` and
   owns the new project.

An administrator who saves, copies or imports something under the old name becomes
the owner of the project, and the account stays shut out.

## Who owns a project

On a server with accounts a project belongs to the account that saved it first, and
its `head.json` names the `owner`. This account and the administrators see the
project. To every other account it does not exist.

A project belongs to nobody when Studio stored it without accounts, or when a version
before 4.3.0 stored it, which recorded no owner. Only an administrator reaches it.
Nothing that is stored tells who made it, so Studio does not guess. An administrator
gives it to an account:

1. `GET /api/studio/projects/owners` lists every project with its `name`, `owner`,
   `project_id` and `owner_active`. `owner` is `null` when the project belongs to
   nobody. `owner_active` says whether the owner can sign in now.
2. `POST /api/studio/projects/{name}/owner` names the account by its principal id:

```json
{"owner": "alice", "project_id": "the project_id of the list"}
```

The answer names the `previous_owner`, and `changed` is `false` when the account had the
project already, so the same request can be sent again. Only the `owner` in `head.json`
changes. The revisions, the comments and the attached recordings stay as they are. The
audit log receives the change before it is made, and without that record the project
keeps its owner.

A request is refused, and nothing changes, in these cases:

| Status | Reason |
|---|---|
| 404 | No project has the name, or it lost its head |
| 409 | The project belongs to an account that the request does not name. Send it as `current_owner` to take the project from it |
| 409 | `project_id` is another one, because the name belongs to another project by now |
| 409 | Studio runs without accounts |
| 422 | No active account has the principal id of `owner` |

A project in the trash is restored first. Both addresses are for administrators;
[admin identity](admin-identity.md) explains how to call them.

## Upgrade a server from a version without owners

This section is about servers with accounts that ran a version before 4.3.0. Those
versions store no owner and check none.

At its first start the new version copies every project that names no owner, with its
history, its comments and those in the trash, to `.before-project-owners` in the project
folder. `projects` in it holds the copy, and `SHA256SUMS` the digest of each copied file.
The folder is open to the running account alone. Neither a project of an account
nor one whose `head.json` cannot be read is copied. If the copy
cannot be completed, Studio does not start and says why; the projects are unchanged. The
copy is made once and Studio never removes it.

After the start the earlier projects belong to nobody.
[Give each one to its author](#who-owns-a-project).

### Go back to the earlier version

Do not start a version before 4.3.0 on the project folder of a newer one. It would show
every project to every account, also those that were saved after the upgrade. Start it on
the copy:

1. Stop Studio.
2. Copy `.before-project-owners/projects` to a folder of its own and check it with
   `sha256sum --check SHA256SUMS` in `.before-project-owners`.
3. Name the new folder in `SC_NEUROCORE_STUDIO_PROJECT_ROOT` and start the earlier version.

That server has the projects as they were before the upgrade. Work that was saved later
stays in the folder of the newer version. An administrator exports it there for its owner.

Version 4.3.0 checks owners, so it can be started on the same folder as a newer version.

## Files that are not workspaces

A file in the project root that is not a readable workspace — a stray
`notes.txt`, a truncated JSON file — is adopted by nobody, left exactly where it
is, and never allowed to take down the listing.

A revision file that cannot be read is omitted from the history listing rather
than reported as an empty workspace, and every error message about a stored
revision is path-free.
