"""Verify the pinned pretrained cache; optional download on an online machine."""
import argparse
from pathlib import Path
from ensemble import ROOT,read,sha

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--download-if-missing',action='store_true');a=p.parse_args()
 provenance=read(ROOT/'Mo_hinh/07_Strong_Models/download_manifest.json')
 cache=ROOT/'outputs/pretrained/chronos-3-mini'
 missing=[n for n in provenance['chronos_files'] if not (cache/n).exists()]
 if missing:
  if not a.download_if_missing:raise FileNotFoundError('Pretrained files absent. Use --download-if-missing on a machine with Internet.')
  from huggingface_hub import snapshot_download
  revision=provenance['chronos_source'].rsplit('/',1)[-1]
  snapshot_download('amazon/chronos-3-mini',revision=revision,local_dir=str(cache),allow_patterns=list(provenance['chronos_files']))
 for name,digest in provenance['chronos_files'].items():
  if sha(cache/name)!=digest:raise ValueError(f'Checksum mismatch: {name}; no inference allowed')
 print('Verified pinned Chronos-3 Mini cache. No model training or upload.')

if __name__=='__main__':main()
