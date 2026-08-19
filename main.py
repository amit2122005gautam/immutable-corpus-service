import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple, Set
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="Immutable Leakage-Safe Corpus Service")

# --- Pure Python CRC32C (Castagnoli 0x82F63B78 polynomial) ---
CRC32C_POLY = 0x82F63B78
CRC32C_TABLE = []
for i in range(256):
    crc = i
    for _ in range(8):
        if crc & 1:
            crc = (crc >> 1) ^ CRC32C_POLY
        else:
            crc >>= 1
    CRC32C_TABLE.append(crc)

def calculate_crc32c(data: bytes) -> str:
    crc = 0xFFFFFFFF
    for byte in data:
        crc = CRC32C_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    crc ^= 0xFFFFFFFF
    return f"{crc:08x}"

# --- ISO Timestamp Parser & Normalizer ---
ISO_REGEX = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?(Z|([+-])(\d{2}):(\d{2}))?$"
)

def parse_and_normalize_iso(ts_str: str) -> Optional[Tuple[datetime, str]]:
    if not isinstance(ts_str, str):
        return None
    match = ISO_REGEX.match(ts_str)
    if not match:
        return None
    
    year, month, day, hour, minute, second, frac, tz_str, sign, tz_h, tz_m = match.groups()
    try:
        y, m, d = int(year), int(month), int(day)
        hh, mm, ss = int(hour), int(minute), int(second)
        ms = int(frac.ljust(3, '0')) if frac else 0
        
        if tz_str and tz_str != "Z":
            th, tm = int(tz_h), int(tz_m)
            if th > 14 or (th == 14 and tm != 0) or tm >= 60:
                return None
            offset_mins = th * 60 + tm
            if sign == "-":
                offset_mins = -offset_mins
            tz = timezone(timedelta(minutes=offset_mins))
        else:
            tz = timezone.utc

        dt = datetime(y, m, d, hh, mm, ss, ms * 1000, tzinfo=tz)
        utc_dt = dt.astimezone(timezone.utc)
        
        formatted_utc = (
            f"{utc_dt.year:04d}-{utc_dt.month:02d}-{utc_dt.day:02d}T"
            f"{utc_dt.hour:02d}:{utc_dt.minute:02d}:{utc_dt.second:02d}."
            f"{utc_dt.microsecond // 1000:03d}Z"
        )
        return utc_dt, formatted_utc
    except ValueError:
        return None

def canonicalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_word_set(text: str) -> Set[str]:
    cleaned = "".join(c if unicodedata.category(c)[0] in ("L", "N") else " " for c in text)
    return set(cleaned.split())

def calculate_jaccard(s1: Set[str], s2: Set[str]) -> float:
    if not s1 and not s2:
        return 1.0
    union_len = len(s1 | s2)
    if union_len == 0:
        return 1.0
    return len(s1 & s2) / union_len

def compact_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

@app.post("/build-corpus")
async def build_corpus(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "INVALID_INPUT"})

    if not isinstance(body, dict):
        return JSONResponse(status_code=400, content={"error": "INVALID_INPUT"})

    policy = body.get("policy")
    objects = body.get("objects")

    if policy is None or not isinstance(policy, dict) or objects is None or not isinstance(objects, list):
        return JSONResponse(status_code=400, content={"error": "INVALID_INPUT"})

    # Validate Policy
    policy_valid = True
    min_dt, max_dt = None, None
    threshold = None

    if "minTime" in policy and "maxTime" in policy and "contaminationThreshold" in policy:
        parsed_min = parse_and_normalize_iso(policy.get("minTime"))
        parsed_max = parse_and_normalize_iso(policy.get("maxTime"))
        thresh_val = policy.get("contaminationThreshold")

        if parsed_min and parsed_max:
            min_dt, _ = parsed_min
            max_dt, _ = parsed_max
            if min_dt > max_dt:
                policy_valid = False
        else:
            policy_valid = False

        if isinstance(thresh_val, (int, float)) and not isinstance(thresh_val, bool):
            val = float(thresh_val)
            if 0.0 <= val <= 1.0:
                threshold = val
            else:
                policy_valid = False
        else:
            policy_valid = False
    else:
        policy_valid = False

    rejected_objects = []
    lineage = []
    valid_rows = []
    rejected_rows_map: Dict[str, Set[str]] = {}

    URI_REGEX = re.compile(r"^gs://[^/]+/.+$")

    for obj in objects:
        reason_codes = set()
        uri = obj.get("uri") if isinstance(obj, dict) else None

        if not isinstance(obj, dict):
            rejected_objects.append({"uri": None, "reasonCodes": ["JSONL_INVALID"]})
            continue

        # 1. URI check
        if not isinstance(uri, str) or not URI_REGEX.match(uri):
            reason_codes.add("URI_INVALID")

        # 2. Generation checks
        gen = obj.get("generation")
        f_gen = obj.get("fetchedGeneration")
        gen_valid = isinstance(gen, str) and gen.isdigit()
        f_gen_valid = isinstance(f_gen, str) and f_gen.isdigit()

        if not (gen_valid and f_gen_valid):
            reason_codes.add("GENERATION_INVALID")
        
        if gen != f_gen:
            reason_codes.add("GENERATION_MISMATCH")

        # 3. CRC32C checks
        crc = obj.get("crc32c")
        crc_syntax_valid = isinstance(crc, str) and bool(re.match(r"^[0-9a-f]{8}$", crc))
        if not crc_syntax_valid:
            reason_codes.add("CRC32C_INVALID")

        content = obj.get("content")
        if isinstance(content, str) and crc_syntax_valid:
            calc_crc = calculate_crc32c(content.encode("utf-8"))
            if calc_crc != crc:
                reason_codes.add("CRC32C_MISMATCH")

        # 4. Schema check
        schema_id = obj.get("schemaId")
        if schema_id != "training-v1" or not isinstance(content, str):
            reason_codes.add("SCHEMA_INVALID")

        # 5. Row checks (JSONL)
        parsed_rows_in_obj = []
        if isinstance(content, str):
            lines = content.splitlines()
            non_blank_lines = [l for l in lines if l.strip()]

            if len(non_blank_lines) == 0:
                reason_codes.add("SCHEMA_INVALID")
            else:
                for line in non_blank_lines:
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            reason_codes.add("SCHEMA_INVALID")
                            continue

                        required_keys = {"id", "entity", "eventTime", "revision", "text"}
                        if set(row.keys()) != required_keys:
                            reason_codes.add("SCHEMA_INVALID")
                            continue

                        r_id, r_ent, r_time, r_rev, r_txt = (
                            row["id"], row["entity"], row["eventTime"], row["revision"], row["text"]
                        )

                        rev_valid = isinstance(r_rev, int) and not isinstance(r_rev, bool) and 0 <= r_rev <= (2**53 - 1)
                        time_parsed = parse_and_normalize_iso(r_time)

                        if not (isinstance(r_id, str) and isinstance(r_ent, str) and isinstance(r_txt, str) and rev_valid and time_parsed):
                            reason_codes.add("SCHEMA_INVALID")
                            continue

                        utc_dt, utc_time_str = time_parsed
                        parsed_rows_in_obj.append({
                            "id": r_id,
                            "entity": canonicalize_text(r_ent),
                            "eventTime": utc_time_str,
                            "eventTime_dt": utc_dt,
                            "revision": r_rev,
                            "text": canonicalize_text(r_txt)
                        })
                    except Exception:
                        reason_codes.add("JSONL_INVALID")

        display_uri = uri if isinstance(uri, str) else None
        if reason_codes:
            rejected_objects.append({
                "uri": display_uri,
                "reasonCodes": sorted(list(reason_codes))
            })
        else:
            lineage.append({
                "uri": uri,
                "generation": gen,
                "crc32c": crc,
                "schemaId": schema_id
            })
            valid_rows.extend(parsed_rows_in_obj)

    # Step 3: Deduplication
    groups: Dict[Tuple[str, str, str], List[dict]] = {}
    for r in valid_rows:
        key = (r["entity"], r["eventTime"], r["text"])
        groups.setdefault(key, []).append(r)

    retained_rows = []
    for key, items in groups.items():
        items.sort(key=lambda x: (-x["revision"], x["id"].encode("utf-8")))
        winner = items[0]
        retained_rows.append(winner)
        for loser in items[1:]:
            rejected_rows_map.setdefault(loser["id"], set()).add("DUPLICATE")

    # Step 4: Policy & Window Validation
    active_rows = []
    for r in retained_rows:
        if not policy_valid:
            rejected_rows_map.setdefault(r["id"], set()).add("POLICY_INVALID")
        else:
            r_dt = r["eventTime_dt"]
            if r_dt < min_dt or r_dt > max_dt:
                rejected_rows_map.setdefault(r["id"], set()).add("OUT_OF_WINDOW")
            else:
                active_rows.append(r)

    # Step 5: Hash Splitting
    splits_raw = {"train": [], "validation": [], "test": []}
    for r in active_rows:
        sha_first_byte = hashlib.sha256(r["entity"].encode("utf-8")).digest()[0]
        bucket = sha_first_byte % 10
        if bucket in (0, 1, 2, 3, 4, 5):
            splits_raw["train"].append(r)
        elif bucket in (6, 7):
            splits_raw["validation"].append(r)
        else:
            splits_raw["test"].append(r)

    # Step 6: Contamination Check
    train_word_sets = [extract_word_set(r["text"]) for r in splits_raw["train"]]
    final_splits = {"train": [], "validation": [], "test": []}
    final_splits["train"] = splits_raw["train"]

    for split_name in ("validation", "test"):
        for r in splits_raw[split_name]:
            eval_words = extract_word_set(r["text"])
            is_contaminated = False
            if threshold is not None:
                for t_words in train_word_sets:
                    if calculate_jaccard(eval_words, t_words) >= threshold:
                        is_contaminated = True
                        break
            if is_contaminated:
                rejected_rows_map.setdefault(r["id"], set()).add("TRAIN_CONTAMINATION")
            else:
                final_splits[split_name].append(r)

    # Step 7: Formatting & Sort Output
    def row_sort_key(r: dict):
        formatted = {
            "id": r["id"],
            "entity": r["entity"],
            "eventTime": r["eventTime"],
            "revision": r["revision"],
            "text": r["text"]
        }
        return (r["id"].encode("utf-8"), compact_json_bytes(formatted))

    formatted_splits = {}
    digests = {}

    for split_name in ("train", "validation", "test"):
        sorted_rows = sorted(final_splits[split_name], key=row_sort_key)
        rows_compact = []
        hasher = hashlib.sha256()

        for r in sorted_rows:
            formatted_row = {
                "id": r["id"],
                "entity": r["entity"],
                "eventTime": r["eventTime"],
                "revision": r["revision"],
                "text": r["text"]
            }
            rows_compact.append(formatted_row)
            line_bytes = json.dumps(formatted_row, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
            hasher.update(line_bytes)

        formatted_splits[split_name] = rows_compact
        digests[split_name] = hasher.hexdigest()

    # Format rejected rows
    formatted_rejected_rows = []
    for row_id, codes in rejected_rows_map.items():
        formatted_rejected_rows.append({
            "id": row_id,
            "reasonCodes": sorted(list(codes), key=lambda c: c.encode("utf-8"))
        })

    def obj_sort_key(x):
        uri_str = x["uri"] if x["uri"] is not None else ""
        return (uri_str.encode("utf-8"), compact_json_bytes(x))

    def row_rej_sort_key(x):
        return (x["id"].encode("utf-8"), compact_json_bytes(x))

    def lineage_sort_key(x):
        return (x["uri"].encode("utf-8"), compact_json_bytes(x))

    formatted_rejected_rows.sort(key=row_rej_sort_key)
    rejected_objects.sort(key=obj_sort_key)
    lineage.sort(key=lineage_sort_key)

    return {
        "splits": formatted_splits,
        "rejectedObjects": rejected_objects,
        "rejectedRows": formatted_rejected_rows,
        "digests": digests,
        "lineage": lineage
    }

@app.get("/")
def health_check():
    return {"status": "ok", "service": "Immutable Corpus Builder"}
