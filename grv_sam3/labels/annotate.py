"""ReVOS train category labels, object level: enumerate objects, label each object once, export.

  python -m grv_sam3.labels.annotate objects --data-root <revos> --out work/labels/revos/objects.json [--sample 200]
  python -m grv_sam3.labels.annotate label   --data-root <revos> --objects work/labels/revos/objects.json \
      --model <model> --api-base <OpenAI-compatible endpoint> --out work/labels/revos/objects_labelled.jsonl
  python -m grv_sam3.labels.annotate export  --data-root <revos> --objects work/labels/revos/objects.json \
      --labels work/labels/revos/objects_labelled.jsonl --out work/labels/revos/revos_labels.json

An expression's word is the word of the object(s) it refers to, so every expression of one object gets the
same word. Each object is shown with a red mask outline on --n-full frames spread over its visible span plus
--n-crop enlarged crops, with up to two of its expressions as hints. The answer is constrained JSON with a
short observation field. The API key is read from $OPENAI_API_KEY (--api-key-env) or --env-file and is never
printed or written.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SYSTEM = """You name objects for a video segmentation dataset. The name you give will be typed into an open-vocabulary video detector to find this object, so it must be the plain, common name of what the object IS.

INPUT
- Several frames from ONE video, in temporal order, followed by close-up crops of the same object.
- In every image the target object is traced with a thin RED OUTLINE along its exact mask. Only the pixels inside the red outline are the target.
- Up to two expressions that annotators wrote about the target. A "referring" expression describes it; a "reasoning" expression describes it indirectly (function, behaviour, a question). They are hints only: they may use a vague or broader word ("object", "animal", "vehicle"), or mention other things the target interacts with. The red outline decides what to name.

NAMING RULES
1. One English category name, singular, lowercase. Prefer a single common noun; use two words only when they form a standard category name that one word would lose or change.
2. Use the everyday basic-level name a detector knows: "dog" (not "pug", "puppy" or "animal"), "car" (not "race car" or "vehicle"), "bird" only when you cannot tell the kind, otherwise e.g. "swan", "parrot".
3. Every human is "person" (not man, woman, boy, girl, child, player, rider, people).
4. No adjectives or extra information: no colour, size, position, material, state, action, number or relation. Write "person", not "man in red shirt"; "cup", not "white plastic cup".
5. Name the outlined thing itself, never the thing it holds, wears, rides, sits on or belongs to. If the outline covers only a part of a larger object (a hand, a wheel, a shoe, a door), name that part and set is_part to true.
6. If the outline covers several things of the same kind, still give the singular name.
7. Never answer "object", "thing", "item", "stuff" or "unknown". If the target is small, blurred or occluded, use all frames and crops and give your best specific name with low confidence.

OUTPUT
Return only this JSON object, filling the fields in this order:
{"observation": "<at most 20 words: what is inside the red outline across the frames>", "category": "<the name>", "is_part": <true|false>, "confidence": "<high|medium|low>"}"""

SCHEMA = {
    "name": "object_category",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["observation", "category", "is_part", "confidence"],
        "properties": {
            "observation": {
                "type": "string",
                "description": "At most 20 words: what is inside the red outline.",
            },
            "category": {"type": "string", "description": "The single detector name of the outlined object."},
            "is_part": {"type": "boolean"},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        },
    },
}

PERSON = {
    "adult",
    "baby",
    "boy",
    "child",
    "girl",
    "human",
    "individual",
    "kid",
    "man",
    "woman",
    "people",
    "men",
    "women",
    "children",
    "boys",
    "girls",
    "kids",
    "person",
    "persons",
    "player",
    "lady",
    "gentleman",
}
KEEP_S = {
    "glasses",
    "scissors",
    "pants",
    "shorts",
    "jeans",
    "trousers",
    "goggles",
    "headphones",
    "sunglasses",
    "tongs",
    "binoculars",
    "pliers",
    "bus",
    "cactus",
    "octopus",
    "walrus",
    "hippopotamus",
    "platypus",
    "asparagus",
    "lotus",
    "compass",
    "grass",
    "glass",
    "dress",
    "mattress",
    "chess",
    "harness",
    "canvas",
    "gas",
    "lens",
    "series",
    "species",
}


IRREG = {
    "buses": "bus",
    "geese": "goose",
    "mice": "mouse",
    "feet": "foot",
    "teeth": "tooth",
    "knives": "knife",
    "leaves": "leaf",
    "wolves": "wolf",
    "shelves": "shelf",
    "oxen": "ox",
    "calves": "calf",
    "loaves": "loaf",
}


def norm(w) -> str:
    w = re.sub(r"\s+", " ", str(w or "").strip().lower()).strip(" .,;:!?\"'")
    w = re.sub(r"^(a|an|the) ", "", w)
    if not w:
        return ""
    parts = w.split(" ")
    last = parts[-1]
    if last in IRREG:
        last = IRREG[last]
    elif last not in KEEP_S and len(last) > 3:
        if last.endswith("ies"):
            last = last[:-3] + "y"
        elif last.endswith(("ches", "shes", "xes", "sses")):
            last = last[:-2]
        elif last.endswith("s") and not last.endswith(("ss", "us", "is")):
            last = last[:-1]
    w = " ".join(parts[:-1] + [last])
    return "person" if w in PERSON else w


def load_env(path):
    if path and Path(path).is_file():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def read_jsonl(path):
    """Records of a jsonl file; a broken line (e.g. the last one, if the process was killed while writing) is skipped."""
    out = []
    if not Path(path).is_file():
        return out
    for l in open(path, encoding="utf-8", errors="replace"):
        if l.strip():
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    return out


class Fatal(RuntimeError):
    """Errors that retrying cannot fix (bad key, no balance, no permission): stop the whole run."""


def first_json(text):
    s = text.find("{")
    while s >= 0:
        depth = 0
        for i in range(s, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                try:
                    d = json.loads(text[s : i + 1])
                    if isinstance(d, dict):
                        return d
                except json.JSONDecodeError:
                    pass
                break
        s = text.find("{", s + 1)
    return {}


# ----------------------------------------------------------------------------- objects
def cmd_objects(a):
    """Every object (anno_id) referred to by a referring/reasoning train expression, with <=2 hint expressions:
    one random reasoning + one random referring (single-target expressions preferred; a multi-target one only when the
    object has no single-target expression of that type). --sample N keeps a random subset (pilot)."""
    from grv_sam3.labels.objects import ReVOSTrain

    ds = ReVOSTrain(a.data_root, a.meta_file)
    rng = random.Random(a.seed)
    t, objs, exprs, n_empty = {}, {}, [], 0
    for vid in sorted(ds.videos):
        for eid, e in ds.videos[vid]["expressions"].items():
            tid = str(e.get("type_id"))
            t[tid] = t.get(tid, 0) + 1
            aids = [str(x) for x in (e.get("anno_id") or [])]
            if tid not in ("0", "1") or not aids:
                continue
            exprs.append(
                dict(
                    key=f"{vid}/{eid}",
                    video_id=vid,
                    exp_id=str(eid),
                    type_id=int(tid),
                    anno_id=aids,
                    exp=e.get("exp", ""),
                )
            )
            for x in aids:
                o = objs.setdefault(
                    f"{vid}/{x}", dict(obj_key=f"{vid}/{x}", video_id=vid, anno_id=x, exprs=[])
                )
                o["exprs"].append(
                    dict(exp_id=str(eid), type_id=int(tid), exp=e.get("exp", ""), single=len(aids) == 1)
                )
    keep = []
    for k in sorted(objs):
        o = objs[k]
        if not ds.visible(o["anno_id"]):
            n_empty += 1
            continue
        hints = []
        for tid, name in ((1, "reasoning"), (0, "referring")):
            pool = [x for x in o["exprs"] if x["type_id"] == tid and x["single"]] or [
                x for x in o["exprs"] if x["type_id"] == tid
            ]
            if pool:
                h = rng.choice(sorted(pool, key=lambda x: x["exp_id"]))
                hints.append(dict(kind=name, exp_id=h["exp_id"], exp=h["exp"], group=not h["single"]))
        o.update(
            hints=hints,
            n_ref=sum(x["type_id"] == 0 for x in o["exprs"]),
            n_reas=sum(x["type_id"] == 1 for x in o["exprs"]),
        )
        o["exprs"] = [x["exp_id"] for x in o["exprs"]]
        keep.append(o)
    if a.sample:
        keep = sorted(rng.sample(keep, min(a.sample, len(keep))), key=lambda o: o["obj_key"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    kept = {o["obj_key"] for o in keep}
    exprs = [e for e in exprs if any(f"{e['video_id']}/{x}" in kept for x in e["anno_id"])]
    Path(a.out).write_text(
        json.dumps(
            dict(type_counts=t, n_videos=len({o["video_id"] for o in keep}), objects=keep, expressions=exprs),
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    hk = Counter("+".join(h["kind"] for h in o["hints"]) for o in keep)
    print(
        f"[objects] train type_id counts {t}; objects {len(keep)} in {len({o['video_id'] for o in keep})} videos "
        f"(skipped {n_empty} without a visible mask); hints {dict(hk)}; group-only hints "
        f"{sum(any(h['group'] for h in o['hints']) for o in keep)}; expressions covered {len(exprs)} -> {a.out}"
    )


# ----------------------------------------------------------------------------- label
class Client:
    def __init__(self, a):
        self.a = a
        self.key = os.environ.get(a.api_key_env)
        if not self.key:
            raise SystemExit(
                f"missing API key: set {a.api_key_env} or pass --env-file (the key is never printed)"
            )
        self.fmt = a.response_format  # json_schema -> json_object -> none, downgraded on HTTP 400
        self.lock = threading.Lock()

    def post(self, payload):
        req = urllib.request.Request(
            self.a.api_base.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            method="POST",
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.a.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def ask(self, content):
        last = None
        for attempt in range(self.a.retries + 1):
            wait = min(2**attempt, 60) + random.random()
            fmt = self.fmt
            payload = {
                "model": self.a.model,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
                "max_tokens": self.a.max_tokens,
            }
            if self.a.temperature >= 0:
                payload["temperature"] = self.a.temperature
            if self.a.reasoning_effort:
                payload["reasoning_effort"] = self.a.reasoning_effort
            if fmt == "json_schema":
                payload["response_format"] = {"type": "json_schema", "json_schema": SCHEMA}
            elif fmt == "json_object":
                payload["response_format"] = {"type": "json_object"}
            try:
                d = self.post(payload)
                msg = d["choices"][0]["message"]
                c = msg.get("content") or ""
                if isinstance(c, list):
                    c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
                j = first_json(c)
                if not norm(j.get("category")):
                    raise ValueError(f"no category in response: {c[:200]!r}")
                return j, c, d.get("usage", {})
            except urllib.error.HTTPError as e:
                try:
                    body = e.read().decode("utf-8", "ignore")[:300]
                except Exception:
                    body = ""
                last = f"HTTP {e.code}: {body}"
                low = body.lower()
                if (
                    e.code == 400
                    and fmt != "none"
                    and ("response_format" in low or "json_schema" in low or "json_object" in low)
                ):
                    with self.lock:
                        if self.fmt == fmt:
                            self.fmt = {"json_schema": "json_object", "json_object": "none"}[fmt]
                            print(
                                f"[label] gateway rejected response_format={fmt}; switching to {self.fmt}",
                                flush=True,
                            )
                    continue
                if e.code in (401, 402, 403) or "insufficient" in low or "quota" in low or "balance" in low:
                    raise Fatal(last)  # key / balance / permission: stop, do not burn retries
                ra = (e.headers or {}).get("Retry-After") if hasattr(e, "headers") else None
                if ra and str(ra).strip().isdigit():
                    wait = min(int(ra), 120) + random.random()
            except Exception as e:  # network / timeout / parse
                last = f"{type(e).__name__}: {e}"
            if attempt < self.a.retries:
                time.sleep(wait)
        raise RuntimeError(last)


def user_text(hints, n_full, n_crop):
    lines = []
    if hints:
        lines.append("Annotator expressions about the target (hints only):")
        for h in hints:
            note = " (written for a group of objects that includes the target)" if h.get("group") else ""
            lines.append(f"- {h['kind']}{note}: \"{h['exp']}\"")
    else:
        lines.append("No annotator expressions are available for this target.")
    lines.append(
        f"Images: {n_full} full frames in temporal order, then {n_crop} close-up crops. "
        "The target is the object inside the red outline. Name it following the rules."
    )
    return "\n".join(lines)


def cmd_label(a):
    from grv_sam3.labels.objects import ReVOSTrain, data_url, object_views

    load_env(a.env_file)
    cli = Client(a)
    pilot = json.loads(Path(a.objects).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lockf = open(str(out) + ".lock", "w")
    try:
        import fcntl

        fcntl.flock(
            lockf, fcntl.LOCK_EX | fcntl.LOCK_NB
        )  # two label runs on one output file would double-pay
    except ImportError:
        pass
    except OSError:
        raise SystemExit(f"another label process is writing {out}")
    if out.is_file() and out.stat().st_size and not out.read_bytes().endswith(b"\n"):
        with open(out, "a", encoding="utf-8") as f:  # killed mid-write: start the next record on a new line
            f.write("\n")
    done = {r["obj_key"] for r in read_jsonl(out) if r.get("status") == "ok"}
    todo = [o for o in pilot["objects"] if o["obj_key"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(
        f"[label] model={a.model} objects {len(pilot['objects'])}, done {len(done)}, to run {len(todo)}",
        flush=True,
    )
    ds = ReVOSTrain(a.data_root, a.meta_file)
    vdir = Path(a.views_dir) if a.views_dir else None
    wlock = threading.Lock()

    def one(o):
        rec = dict(obj_key=o["obj_key"], video_id=o["video_id"], anno_id=o["anno_id"], model=a.model)
        t0 = time.time()
        try:
            views, fr = object_views(
                ds, o["video_id"], o["anno_id"], a.n_full, a.n_crop, a.full_edge, a.crop_edge, a.crop_pick
            )
            if vdir:
                d = vdir / o["obj_key"].replace("/", "__")
                if not d.is_dir():
                    d.mkdir(parents=True, exist_ok=True)
                    for i, (lab, im) in enumerate(views):
                        im = im.copy()
                        if a.views_edge > 0:
                            im.thumbnail(
                                (a.views_edge, a.views_edge)
                            )  # thumbnail for inspection only; the API receives the original image
                        im.save(d / f"{i:02d}_{lab.replace(' ', '_')}.jpg", quality=85)
            hints = [] if a.no_expr else o.get("hints", [])
            content = []
            content = [{"type": "text", "text": user_text(hints, len(fr), len(views) - len(fr))}]
            for lab, im in views:
                content += [
                    {"type": "text", "text": lab},
                    {"type": "image_url", "image_url": {"url": data_url(im)}},
                ]
            j, raw, usage = cli.ask(content)
            rec.update(
                status="ok",
                category=norm(j.get("category")),
                raw_category=j.get("category"),
                is_part=bool(j.get("is_part")),
                confidence=j.get("confidence"),
                observation=j.get("observation"),
                frames=fr,
                n_hints=len(hints),
                usage=usage,
                raw=raw[:2000],
            )
        except Fatal:
            raise
        except Exception as e:
            rec.update(status="error", error=str(e)[:500])
        rec["sec"] = round(time.time() - t0, 1)
        with wlock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    n_ok = n_err = streak = 0
    stop = ""
    ex = ThreadPoolExecutor(max_workers=a.workers)
    try:
        futs = [ex.submit(one, o) for o in todo]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Fatal as e:
                stop = f"non-retryable API error (key / quota / permission): {str(e)[:200]}"
                break
            n_ok += r["status"] == "ok"
            n_err += r["status"] != "ok"
            streak = 0 if r["status"] == "ok" else streak + 1
            msg = r.get("category") if r["status"] == "ok" else "ERROR " + r.get("error", "")[:160]
            print(f"[{i}/{len(todo)}] {r['obj_key']} -> {msg} ({r['sec']}s)", flush=True)
            if a.max_fail_streak and streak >= a.max_fail_streak:
                stop = f"{streak} objects failed in a row (gateway down or rate-limited); stopping, rerun the same command to resume"
                break
    except KeyboardInterrupt:
        stop = "interrupted (Ctrl-C)"
    finally:
        ex.shutdown(
            wait=bool(not stop), cancel_futures=True
        )  # stop: drop queued objects; in-flight ones still get written
    if stop:
        print(
            f"[label] stopped: {stop}. Finished objects are in {out}; rerun the same command to resume.",
            flush=True,
        )
    print(
        f"[label] this run: ok {n_ok}, error {n_err} -> {out} (rerun to fill failed or missing objects)",
        flush=True,
    )
    recs = read_jsonl(out)
    ok_keys = {r["obj_key"] for r in recs if r.get("status") == "ok"}
    left = sum(o["obj_key"] not in ok_keys for o in pilot["objects"])
    print(
        f"[label] overall: {len(ok_keys)}/{len(pilot['objects'])} objects labelled, {left} remaining",
        flush=True,
    )
    tin = tout = 0
    for rec_ in recs:
        u = rec_.get("usage") or {}
        tin += u.get("prompt_tokens") or 0
        tout += u.get("completion_tokens") or 0
    print(f"[label] tokens so far in {out.name}: input {tin:,}, output {tout:,}", flush=True)


# ----------------------------------------------------------------------------- export
def cmd_export(a):
    """Object words -> expression-level records (video_id / exp_id / expression / category), read by
    grv_sam3.labels.ground_data. Word of an object = the first label file that labelled it (files in
    priority order; a later file only fills objects the earlier ones failed on)."""
    objs = json.loads(Path(a.objects).read_text(encoding="utf-8"))
    labs = []
    for f in a.labels:
        d = {}
        for r in read_jsonl(f):
            if r.get("status") == "ok":
                d[r["obj_key"]] = r
        labs.append(d)
    word, how = {}, Counter()
    for o in objs["objects"]:
        k = o["obj_key"]
        rs = [(i, d[k]) for i, d in enumerate(labs) if k in d]
        if not rs:
            how["no_label"] += 1
            continue
        word[k] = (rs[0][1]["category"], rs[0][1]["model"])
        how[f"from_file_{rs[0][0] + 1}"] += 1
    recs, st = [], Counter()
    for e in objs["expressions"]:
        ks = [f"{e['video_id']}/{x}" for x in e["anno_id"]]
        ws = [word[k][0] for k in ks if k in word]
        if len(ws) < len(ks):
            st["missing_object_word"] += 1
            continue
        c = Counter(ws)
        if len(c) > 1:
            st["mixed_multi_target"] += 1
            if a.mixed == "skip":
                continue
        cat = c.most_common(1)[0][0]
        recs.append(
            dict(
                sample_id=f"revos:{e['video_id']}:{e['exp_id']}",
                video_id=e["video_id"],
                exp_id=int(e["exp_id"]),
                expression=e["exp"],
                raw_category=cat,
                category=cat,
                normalization="object_level",
                num_targets=len(e["anno_id"]),
                anno_id=[int(x) for x in e["anno_id"]],
                type_id=e["type_id"],
                object_words={k: word[k][0] for k in ks},
                source="object_level:" + "+".join(sorted({word[k][1] for k in ks})),
            )
        )
        st["exported"] += 1
    Path(a.out).write_text(
        json.dumps(
            dict(
                schema_version=2,
                created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                summary=dict(
                    objects=dict(how), expressions=dict(st), label_files=a.labels, mixed_policy=a.mixed
                ),
                records=recs,
            ),
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"[export] objects {dict(how)}; expressions {dict(st)} -> {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["objects", "label", "export"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--meta-file", default="meta_expressions_train_.json")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--sample", type=int, default=0, help="objects: keep a random subset of N objects (pilot)"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--objects", default="", help="objects json from the objects step")
    ap.add_argument("--labels", nargs="*", default=[], help="export: label jsonl files, in priority order")
    ap.add_argument(
        "--mixed",
        default="skip",
        choices=["skip", "majority"],
        help="export: multi-target expressions whose objects got different words",
    )

    ap.add_argument("--model", default="")
    ap.add_argument(
        "--api-base",
        default=os.environ.get("OPENAI_BASE_URL", ""),
        help="OpenAI-compatible endpoint, e.g. https://api.openai.com/v1",
    )
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--env-file", default="")
    ap.add_argument(
        "--response-format", default="json_schema", choices=["json_schema", "json_object", "none"]
    )
    ap.add_argument(
        "--reasoning-effort",
        default="",
        help="e.g. low/medium/high for thinking models; empty = model default",
    )
    ap.add_argument(
        "--temperature", type=float, default=0.0, help="<0 = do not send (some thinking models reject it)"
    )
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument(
        "--retries", type=int, default=5, help="per object; backoff 1,2,4,...,60 s (+Retry-After)"
    )
    ap.add_argument(
        "--max-fail-streak",
        type=int,
        default=30,
        help="stop after this many consecutive failed objects (0 = never)",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-full", type=int, default=4)
    ap.add_argument("--n-crop", type=int, default=2)
    ap.add_argument("--full-edge", type=int, default=0, help="0 = original resolution")
    ap.add_argument(
        "--crop-edge",
        type=int,
        default=448,
        help="crops smaller than this are enlarged to it; larger ones keep original pixels",
    )
    ap.add_argument("--no-expr", action="store_true", help="do not show any expression hints")
    ap.add_argument("--views-dir", default="", help="save the images sent (once per object) for the report")
    ap.add_argument(
        "--crop-pick",
        default="segment",
        choices=["segment", "ends", "largest"],
        help="close-up frames: segment = largest mask in each half of the visible span (default); "
        "ends = first/last full frame; largest = largest masks overall",
    )
    ap.add_argument(
        "--views-edge",
        type=int,
        default=640,
        help="saved view thumbnails max edge (0 = original); API always gets the original",
    )
    a = ap.parse_args(argv)
    if a.step == "objects":
        return cmd_objects(a)
    if a.step == "export":
        return cmd_export(a)
    if not a.objects or not a.model or not a.api_base:
        raise SystemExit("label needs --objects, --model and --api-base")
    return cmd_label(a)


if __name__ == "__main__":
    main()
