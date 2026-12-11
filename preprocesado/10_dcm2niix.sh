#!/usr/bin/env bash
[[ -n "${STATE_DIR:-}" ]] || { H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; source "$H/config/pipeline.env"; source "$H/lib/stage.sh"; }

process_item(){
  local id="$1"
  local dicom_id="${id%$ID_SUFFIX}"   # UPENN-GBM-00001_11 -> UPENN-GBM-00001
  local src="$DICOM_IMAGES/$dicom_id"
  local out="$DIR_RAWDATA/$id"

  if [[ ! -d "$src" ]]; then
    logstage "  $id: NO existe carpeta DICOM $src -> FAIL"; return 4
  fi

  if [[ "$DRY_RUN" != "1" ]]; then rm -rf "$out"; mkdir -p "$out"; fi
  logstage "  $id: dcm2niix $src -> $out"

  local rc=0
  run_ext "$DCM2NIIX_BIN" -z y -b y -ba n -p y -f "%s_%d" -o "$out" "$src" || rc=$?

  if [[ "$DRY_RUN" != "1" ]]; then
    local n; n="$(find "$out" -name '*.nii.gz' 2>/dev/null | wc -l)"
    if (( n == 0 )); then logstage "  $id: 0 NIfTI producidos -> FAIL"; return 5; fi
    logstage "  $id: $n series convertidas"
  fi
  return $rc
}

verify_item(){
  compgen -G "$DIR_RAWDATA/$1/*.nii.gz" >/dev/null 2>&1
}

stage_main 10_dcm2niix cpu manifest_ids

if [[ "$DRY_RUN" != "1" ]]; then
  mkdir -p "$DIR_TABLES"
  logstage "  reconstruyendo acquisition_metadata.csv desde sidecars..."
  "$INGEST_PY" - "$DIR_RAWDATA" "$DIR_TABLES/acquisition_metadata.csv" <<'PY'
import sys, os, json, glob, csv
rawdir, out = sys.argv[1], sys.argv[2]
def ms(v): return "" if v is None else round(float(v)*1000, 1)
def j(v): return "" if v is None else ("/".join(map(str,v)) if isinstance(v,list) else v)
cols = ["ID","series_file","SeriesNumber","SeriesDescription","ProtocolName",
        "ScanningSequence","SequenceVariant","ScanOptions","MRAcquisitionType",
        "RepetitionTime_ms","EchoTime_ms","InversionTime_ms","FlipAngle",
        "MagneticFieldStrength","Manufacturer","ManufacturersModelName",
        "SliceThickness","SpacingBetweenSlices","Rows","Columns","EchoTrainLength",
        "AcquisitionTime","ImageType","ContrastBolusAgent"]
rows=[]
for pid in sorted(os.listdir(rawdir)):
    pdir=os.path.join(rawdir,pid)
    if not os.path.isdir(pdir): continue
    for jf in sorted(glob.glob(os.path.join(pdir,"*.json"))):
        if os.path.basename(jf).startswith("_"): continue
        try: d=json.load(open(jf))
        except Exception: continue
        rows.append({
          "ID":pid, "series_file":os.path.basename(jf)[:-5]+".nii.gz",
          "SeriesNumber":d.get("SeriesNumber",""),
          "SeriesDescription":d.get("SeriesDescription",""),
          "ProtocolName":d.get("ProtocolName",""),
          "ScanningSequence":j(d.get("ScanningSequence")),
          "SequenceVariant":j(d.get("SequenceVariant")),
          "ScanOptions":j(d.get("ScanOptions")),
          "MRAcquisitionType":d.get("MRAcquisitionType",""),
          "RepetitionTime_ms":ms(d.get("RepetitionTime")),
          "EchoTime_ms":ms(d.get("EchoTime")),
          "InversionTime_ms":ms(d.get("InversionTime")),
          "FlipAngle":d.get("FlipAngle",""),
          "MagneticFieldStrength":d.get("MagneticFieldStrength",""),
          "Manufacturer":d.get("Manufacturer",""),
          "ManufacturersModelName":d.get("ManufacturersModelName",""),
          "SliceThickness":d.get("SliceThickness",""),
          "SpacingBetweenSlices":d.get("SpacingBetweenSlices",""),
          "Rows":d.get("Rows",""), "Columns":d.get("Columns",""),
          "EchoTrainLength":d.get("EchoTrainLength",""),
          "AcquisitionTime":d.get("AcquisitionTime",""),
          "ImageType":j(d.get("ImageType")),
          "ContrastBolusAgent":d.get("ContrastBolusAgent",""),
        })
tmp=out+".tmp"
with open(tmp,"w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=cols); w.writeheader(); w.writerows(rows)
os.replace(tmp,out)
print(f"    acquisition_metadata.csv: {len(rows)} series de {len(set(r['ID'] for r in rows))} pacientes")
PY
fi
