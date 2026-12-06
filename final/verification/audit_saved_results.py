"""Audit the saved final experiment evidence without running model code or training.

Example from the repository root:
  python final/verification/audit_saved_results.py \
    --results-root final/experiment \
    --notebook final/Jaida_NLP_Final_Ablations.ipynb \
    --output-dir final/verification

The optional --source-zip records the original archive's checksum when the archive
is available. All evidence checks use the extracted results and executed notebook.
An editorial_revision.json beside this script, or supplied with --editorial-revision,
can document specific post-execution source-text edits. Historical run contracts
remain unchanged; the revision checks do not claim that edited bytes were executed.
"""

from pathlib import Path
from collections import Counter, defaultdict
from html.parser import HTMLParser
import argparse, ast, base64, csv, hashlib, io, json, math, re, zipfile

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--results-root', required=True, type=Path,
                    help='Extracted original results directory containing EXPORT_MANIFEST.json.')
parser.add_argument('--notebook', required=True, type=Path,
                    help='Executed final ablations notebook (.ipynb).')
parser.add_argument('--output-dir', required=True, type=Path,
                    help='Directory for final_results_audit.json and final_results_audit.md.')
parser.add_argument('--source-zip', type=Path,
                    help='Optional original results ZIP; records its checksum as provenance metadata.')
parser.add_argument('--editorial-revision', type=Path,
                    help='Optional editorial revision map; defaults to editorial_revision.json beside this script when present.')
args = parser.parse_args()
ROOT = args.results_root.resolve()
NB_PATH = args.notebook.resolve()
OUT = args.output_dir.resolve()
SOURCE_ZIP = args.source_zip.resolve() if args.source_zip else None
default_revision = Path(__file__).resolve().with_name('editorial_revision.json')
REVISION_PATH = args.editorial_revision.resolve() if args.editorial_revision else (default_revision if default_revision.is_file() else None)
if not ROOT.is_dir():
    parser.error('--results-root must be an existing directory')
if not NB_PATH.is_file():
    parser.error('--notebook must be an existing file')
if SOURCE_ZIP is not None and not SOURCE_ZIP.is_file():
    parser.error('--source-zip must be an existing file when supplied')
if REVISION_PATH is not None and not REVISION_PATH.is_file():
    parser.error('--editorial-revision must be an existing file when supplied')
OUT.mkdir(parents=True, exist_ok=True)
CONDITIONS = ['released', 'full_unweighted', 'frozen_encoder', 'full_weighted']
SPLITS = ['validation', 'source_test', 'hatecheck']
EXPECTED = {'validation': (1921, 1328, 593), 'source_test': (1923, 1329, 594), 'hatecheck': (3728, 1165, 2563)}
checks = []

def check(test, label):
    checks.append({'check': label, 'passed': bool(test)})
    if not test:
        raise AssertionError(label)

def js(path):
    return json.loads(path.read_text())

def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None

def module_body_sha256(source):
    """Hash the AST after removing only its first module-level docstring."""
    tree = ast.parse(source)
    if (tree.body and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
            and isinstance(tree.body[0].value.value, str)):
        tree.body = tree.body[1:]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()

def near(a, b):
    return a is None and b is None or a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)

def metrics(data):
    cm = Counter((int(r['label']), int(float(r['hate_score']) >= 0.5)) for r in data)
    tn, fp, fn, tp = cm[(0,0)], cm[(0,1)], cm[(1,0)], cm[(1,1)]
    f1_positive = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0
    f1_negative = 2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else 0.0
    return {'n':len(data), 'threshold':0.5, 'tn':tn, 'fp':fp, 'fn':fn, 'tp':tp,
            'accuracy':(tn+tp)/len(data), 'precision_hate':tp/(tp+fp) if tp+fp else 0.0,
            'recall_hate':tp/(tp+fn) if tp+fn else 0.0,
            'macro_f1':(f1_positive+f1_negative)/2,
            'fpr':fp/(fp+tn) if fp+tn else None, 'fnr':fn/(fn+tp) if fn+tp else None}

def parse_num(v):
    return None if v is None or str(v).strip() in ['', 'NaN', 'nan', 'None'] else float(v)

manifest = js(ROOT/'EXPORT_MANIFEST.json')
revision = js(REVISION_PATH) if REVISION_PATH is not None else None
revision_files = {}
if revision is not None:
    check(isinstance(revision, dict) and revision.get('kind')=='post_execution_documentation_revision',
          'Editorial map explicitly identifies a post-execution documentation revision')
    digest_fields = ['original_export_manifest_sha256', 'original_notebook_sha256',
                     'revised_notebook_sha256', 'original_notebook_bundle_sha256',
                     'revised_notebook_bundle_sha256', 'notebook_outputs_sha256']
    check(all(is_sha256(revision.get(k)) for k in digest_fields), 'Editorial map provenance digests are valid SHA-256 values')
    check(sha(ROOT/'EXPORT_MANIFEST.json')==revision['original_export_manifest_sha256'],
          'Historical export manifest is unchanged and matches the editorial map')
    check(revision['original_notebook_sha256']!=revision['revised_notebook_sha256']
          and revision['original_notebook_bundle_sha256']!=revision['revised_notebook_bundle_sha256'],
          'Editorial map distinguishes original and revised notebook and bundle bytes')
    revision_files = revision.get('files')
    allowed = {'project.py', 'final_experiments.py', 'README_FINAL.md', 'source_bundle.json', 'SOURCE_MANIFEST.json'}
    check(isinstance(revision_files, dict) and set(revision_files)==allowed,
          'Editorial map covers exactly the five permitted source/documentation files')
    for rel, entry in revision_files.items():
        check(isinstance(entry, dict)
              and is_sha256(entry.get('original_sha256')) and is_sha256(entry.get('revised_sha256'))
              and type(entry.get('original_bytes')) is int and entry['original_bytes']>=0
              and type(entry.get('revised_bytes')) is int and entry['revised_bytes']>=0
              and isinstance(entry.get('change_kind'), str) and bool(entry['change_kind'].strip()),
              'Editorial file map has precise hash/size/change metadata: '+rel)
        historical = manifest['files'].get(rel)
        check(historical is not None and entry['original_sha256']==historical['sha256']
              and entry['original_bytes']==historical['bytes'],
              'Editorial original hash/size matches historical export record: '+rel)
        check(entry['original_sha256']!=entry['revised_sha256'], 'Editorial file is identified as changed: '+rel)
        path = ROOT/rel
        check(path.is_file() and sha(path)==entry['revised_sha256']
              and path.stat().st_size==entry['revised_bytes'],
              'Current documented revision matches mapped hash and byte count: '+rel)
        if rel.endswith('.py'):
            check(is_sha256(entry.get('semantic_sha256'))
                  and module_body_sha256(path.read_text())==entry['semantic_sha256'],
                  'Current module body matches the recorded pre-edit semantic hash: '+rel)
        elif rel=='source_bundle.json':
            source_records = js(path)
            python_records = {name:record for name,record in source_records.items()
                              if name.endswith('.py') and isinstance(record,dict) and isinstance(record.get('content'),str)}
            semantic_hashes = entry.get('python_content_semantic_sha256')
            check(isinstance(semantic_hashes,dict) and bool(python_records)
                  and set(semantic_hashes)==set(python_records),
                  'Stored-source semantic map covers every Python content entry')
            for name, record in python_records.items():
                check(is_sha256(semantic_hashes[name])
                      and module_body_sha256(record['content'])==semantic_hashes[name],
                      'Stored Python module body matches recorded pre-edit semantic hash: '+name)
                check(record.get('edited_content_sha256')==hashlib.sha256(record['content'].encode()).hexdigest()
                      and isinstance(record.get('editorial_note'),str) and bool(record['editorial_note'].strip()),
                      'Edited stored Python content is explicitly distinguished from its historical upstream record: '+name)
        elif rel=='SOURCE_MANIFEST.json':
            check(entry['change_kind']=='packaging_manifest', 'Revised source manifest is identified as packaging metadata')
            source_manifest=js(path)
            check(isinstance(source_manifest.get('files'),dict) and len(source_manifest['files'])==19,
                  'Current source manifest covers the 19 packaged source/reference files')
            check(bool(source_manifest.get('documentation_revision')),
                  'Current source manifest explains the documentation revision')
            for name, source_entry in source_manifest['files'].items():
                source_path=Path(name)
                check(not source_path.is_absolute() and '..' not in source_path.parts
                      and name in manifest['files'], 'Current source manifest path belongs to the historical export: '+name)
                current=ROOT/name
                check(sha(current)==source_entry['sha256'] and current.stat().st_size==source_entry['bytes'],
                      'Current source manifest checksum matches packaged content: '+name)

def matches_historical_or_editorial(rel, expected_sha, expected_bytes=None):
    """Keep original hash checks strict except for explicitly verified mapped text edits."""
    path=ROOT/rel
    if rel in revision_files:
        entry=revision_files[rel]
        return (entry['original_sha256']==expected_sha
                and (expected_bytes is None or entry['original_bytes']==expected_bytes)
                and sha(path)==entry['revised_sha256']
                and path.stat().st_size==entry['revised_bytes'])
    return sha(path)==expected_sha and (expected_bytes is None or path.stat().st_size==expected_bytes)

actual_files = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
check(actual_files == set(manifest['files'])|{'EXPORT_MANIFEST.json'}, 'Export manifest lists exactly every extracted file except itself')
for rel, entry in manifest['files'].items():
    label = 'Historical export identity bridged by the documented editorial revision: ' if rel in revision_files else 'Original export hash and byte count: '
    check(matches_historical_or_editorial(rel,entry['sha256'],entry['bytes']), label+rel)

split_ids = {}
source_check = js(ROOT/'evidence/prepared_data_checks.json')['splits']
for split in ['train','val','test']:
    p=ROOT/'results'/f'hatexplain_{split}_ids.csv'
    orig=ROOT/'reference/split_ids'/p.name
    data=rows(p)
    check(p.read_bytes()==orig.read_bytes(), 'Original split byte identity: '+split)
    check(sha(p)==source_check[split]['source_file_sha256'], 'Prepared split SHA256: '+split)
    git_blob=hashlib.sha1(b'blob '+str(p.stat().st_size).encode()+b'\0'+p.read_bytes()).hexdigest()
    check(git_blob==source_check[split]['source_blob_sha1'], 'Original Git split blob hash: '+split)
    check(len({r['id'] for r in data})==len(data), 'Unique split IDs: '+split)
    check(all(int(r['label'])==int(r['label_original']=='hatespeech') for r in data), 'Original-to-binary label mapping: '+split)
    split_ids[split]={r['id']:int(r['label']) for r in data}
check(not(set(split_ids['train'])&set(split_ids['val']) or set(split_ids['train'])&set(split_ids['test']) or set(split_ids['val'])&set(split_ids['test'])), 'Source split IDs disjoint')

configs={}
result={}
predictions={}
history={}
per_run_artifacts=0
for condition in CONDITIONS:
    directory=ROOT/'runs'/condition
    status=js(directory/'status.json')
    cfg=js(directory/'run_config.json')
    configs[condition]=cfg
    check(status['status']=='completed', 'Completed status: '+condition)
    check(status['artifacts_manifest_sha256']==sha(directory/'artifacts.json'), 'Status verifies artifact manifest: '+condition)
    artifacts=js(directory/'artifacts.json')
    for rel, expected_sha in artifacts.items():
        check(sha(directory/rel)==expected_sha, 'Per-run artifact hash: '+condition+'/'+rel)
        per_run_artifacts+=1
    check(cfg['hate_index']==1 and cfg['id2label']=={'0':'NON_HATE','1':'HATE'}, 'Positive label index: '+condition)
    for source_name, expected_sha in cfg['contract']['source_sha256'].items():
        path = ROOT/source_name
        if not path.exists(): path=ROOT/'results'/source_name
        rel=path.relative_to(ROOT).as_posix()
        label = 'Historical executed-source record and documented current editorial hash: ' if rel in revision_files else 'Executed code/data lock checksum: '
        check(matches_historical_or_editorial(rel,expected_sha), label+condition+'/'+source_name)
    result[condition]={}
    predictions[condition]={}
    for split in SPLITS:
        data=rows(directory/f'{split}_predictions.csv')
        predictions[condition][split]=data
        check(len({r['id'] for r in data})==len(data), 'Unique prediction IDs: '+condition+'/'+split)
        check(all(int(r['label']) in (0,1) and math.isfinite(float(r['hate_score'])) and 0<=float(r['hate_score'])<=1 and int(r['prediction'])==int(float(r['hate_score'])>=0.5) for r in data), 'Valid labels/scores/threshold decisions: '+condition+'/'+split)
        counts=(len(data), sum(int(r['label'])==0 for r in data), sum(int(r['label'])==1 for r in data))
        check(counts==EXPECTED[split], 'Expected split counts: '+condition+'/'+split)
        if split!='hatecheck':
            wanted=split_ids[{'validation':'val','source_test':'test'}[split]]
            check({r['id']:int(r['label']) for r in data}==wanted, 'Prediction IDs/labels match reserved split: '+condition+'/'+split)
        measured=metrics(data)
        saved=js(directory/f'{split}_metrics.json')
        check(set(measured)==set(saved) and all(near(measured[k],saved[k]) for k in measured), 'Independent full metric recomputation: '+condition+'/'+split)
        result[condition][split]=measured
    hc=predictions[condition]['hatecheck']
    categories=defaultdict(list)
    for row in hc:categories[row['functionality']].append(row)
    cat_saved=rows(directory/'hatecheck_categories.csv')
    check(len(categories)==len(cat_saved)==29, 'All 29 HateCheck functionalities: '+condition)
    for row in cat_saved:
        actual=metrics(categories[row['functionality']])
        check(all(near(actual[k],parse_num(row[k])) for k in actual), 'Category metric recomputation: '+condition+'/'+row['functionality'])
    expected_errors=[r for r in hc if r['label']!=r['prediction']]
    check(rows(directory/'hatecheck_error_ids.csv')==expected_errors, 'Exact ordered error IDs and metadata: '+condition)
    if condition!='released':
        hist=rows(directory/'training_history.csv')
        history[condition]=hist
        check([int(r['epoch']) for r in hist]==[1,2], 'Two trained epochs: '+condition)
        best=max(hist,key=lambda r:float(r['validation_macro_f1']))
        check(int(best['epoch'])==cfg['selected_epoch']==status['selected_epoch'], 'Best validation epoch selection: '+condition)
        check(near(float(best['validation_macro_f1']),cfg['selected_validation_macro_f1']) and near(float(best['validation_macro_f1']),result[condition]['validation']['macro_f1']), 'Selected epoch metric identity: '+condition)
        check(cfg['classifier_before_sha256']!=cfg['classifier_after_sha256'], 'Saved selected classifier changed: '+condition)
        check(int(hist[-1]['optimizer_steps_total'])==cfg['optimizer_steps_total'], 'Optimizer count matches history: '+condition)
        check(cfg['optimizer_steps_total']+sum(int(r['amp_skipped_steps_epoch']) for r in hist)==1918, 'Successful plus AMP-skipped updates equal planned total: '+condition)

common=['config','datasets','source_sha256','environment','model_id','model_revision']
for condition in CONDITIONS:
    check(all(configs[condition]['contract'][k]==configs['released']['contract'][k] for k in common), 'Shared experiment contract: '+condition)
    for split in SPLITS:
        base=predictions['released'][split]
        current=predictions[condition][split]
        columns=[k for k in base[0] if k not in ['hate_score','prediction']]
        check([[r[k] for k in columns] for r in base]==[[r[k] for k in columns] for r in current], 'Identical ordered evaluation examples: '+condition+'/'+split)
frozen=configs['frozen_encoder']
check(frozen['encoder_before_sha256']==frozen['encoder_after_sha256'], 'Saved frozen encoder parameter hashes identical')
check(frozen['trainable_parameters']==1538 and frozen['trainable_parameter_names']==['classifier.weight','classifier.bias'], 'Classifier-only trainable parameter set')
check(frozen['gradient_checkpointing'] is False and all(configs[c]['gradient_checkpointing'] is True for c in ['full_unweighted','full_weighted']), 'Checkpointing policy matches frozen/full definitions')
check(all(configs[c]['dropout_policy']==frozen['dropout_policy'] for c in CONDITIONS if c!='released'), 'Same training dropout policy')
check(all(configs[c]['trainable_parameters']==configs[c]['total_parameters']==167357954 for c in ['full_unweighted','full_weighted']), 'All parameters trainable in full variants')
train_count=Counter(split_ids['train'].values())
weights=[len(split_ids['train'])/(2*train_count[c]) for c in [0,1]]
check(all(math.isclose(a,b,rel_tol=1e-7) for a,b in zip(weights, configs['full_weighted']['class_weights_model_order'])), 'Class weights independently match training counts')

comparison=rows(ROOT/'results/final_comparison.csv')
check(len(comparison)==12, 'All 12 condition/evaluation summary rows present')
for row in comparison:
    c,s=row['condition'],row['evaluation']
    check(all(near(result[c][s][k],parse_num(row[k])) for k in result[c][s]), 'Combined table matches independent metrics: '+c+'/'+s)
    check(parse_num(row['selected_epoch'])==configs[c].get('selected_epoch'), 'Summary selected epoch: '+c+'/'+s)
for split in SPLITS:
    check(rows(ROOT/'results'/f'final_{split}_comparison.csv')==[r for r in comparison if r['evaluation']==split], 'Split comparison is exact combined-table subset: '+split)
check(rows(ROOT/'results/final_run_status.csv')==[{'condition':c,'status':'completed'} for c in CONDITIONS], 'Final status CSV complete')
for row in rows(ROOT/'results/final_ablation_deltas.csv'):
    c,s,ref=row['condition'],row['evaluation'],row['reference']
    check(ref=='full_unweighted', 'Ablation reference: '+c+'/'+s)
    check(all(near(float(row['delta_'+k]),result[c][s][k]-result[ref][s][k]) for k in ['accuracy','macro_f1','recall_hate','fpr','fnr']), 'Ablation deltas independently recomputed: '+c+'/'+s)

notebook=js(NB_PATH)
code=[c for c in notebook['cells'] if c['cell_type']=='code']
if revision is not None:
    check(sha(NB_PATH)==revision['revised_notebook_sha256'], 'Current notebook matches its documented post-execution revision hash')
    retained_outputs=[{'outputs':cell.get('outputs',[]),'execution_count':cell.get('execution_count')} for cell in code]
    output_hash=hashlib.sha256(json.dumps(retained_outputs,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    check(output_hash==revision['notebook_outputs_sha256'], 'Retained notebook outputs/execution counts match the recorded original-output digest')
check([c['execution_count'] for c in code]==list(range(1,11)), 'Notebook execution counts 1 through 10')
check(not any(o.get('output_type')=='error' for c in code for o in c.get('outputs',[])), 'No notebook error output objects')
setup=ast.parse(''.join(code[1]['source']))
literals={t.id:ast.literal_eval(node.value) for node in setup.body if isinstance(node,ast.Assign) for t in node.targets if isinstance(t,ast.Name) and t.id in ['BUNDLE_B64','PAYLOAD_SHA']}
payload=base64.b64decode(literals['BUNDLE_B64'])
check(hashlib.sha256(payload).hexdigest()==literals['PAYLOAD_SHA'], 'Notebook embedded bundle hash valid')
if revision is not None:
    check(literals['PAYLOAD_SHA']==revision['revised_notebook_bundle_sha256'],
          'Current embedded source bundle matches the documented revised bundle hash')
with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
    bundle_files=bundle.namelist()
    for rel in bundle_files:
        label='Current embedded editorial source equals current packaged source: ' if revision is not None else 'Executed embedded source equals exported source: '
        check((ROOT/rel).read_bytes()==bundle.read(rel), label+rel)

class Tables(HTMLParser):
    def __init__(self):
        super().__init__();self.depth=0;self.incell=False;self.tables=[];self.table=[];self.row=[];self.cell=''
    def handle_starttag(self,tag,attrs):
        if tag=='table':
            self.depth+=1
            if self.depth==1:self.table=[]
        elif self.depth and tag=='tr':self.row=[]
        elif self.depth and tag in ['th','td']:self.incell=True;self.cell=''
    def handle_endtag(self,tag):
        if self.depth and tag in ['th','td'] and self.incell:self.row.append(self.cell.strip());self.incell=False
        elif self.depth and tag=='tr':self.table.append(self.row)
        elif tag=='table' and self.depth:
            self.depth-=1
            if not self.depth:self.tables.append(self.table)
    def handle_data(self,data):
        if self.incell:self.cell+=data

nb_tables=[]
for o in code[7]['outputs']:
    html=o.get('data',{}).get('text/html')
    if html:
        parser=Tables();parser.feed(''.join(html));nb_tables.extend(parser.tables)
check(len(nb_tables)==3, 'Notebook Step 8 has three rendered data tables')
for idx,table in enumerate(nb_tables):
    header=table[0]
    data=[dict(zip(header,r)) for r in table[1:]]
    if idx==0:
        check({r['condition']:r['status'] for r in data}=={c:'completed' for c in CONDITIONS}, 'Notebook rendered completion table matches archive')
    else:
        split={1:'hatecheck',2:'source_test'}[idx]
        for row in data:
            c=row['condition']
            actual=result[c][split]
            check(all(abs(float(row[k])-actual[k])<=0.000000500001 for k in actual if k in row), 'Notebook displayed six-decimal metrics match archive: '+c+'/'+split)
            check(parse_num(row['selected_epoch'])==configs[c].get('selected_epoch'), 'Notebook displayed selected epoch matches archive: '+c+'/'+split)

all_text='\n'.join(''.join(o.get('text',[])) for c in code for o in c['outputs'])
check('ALL FOUR CONDITIONS COMPLETED AND VERIFIED.' in all_text, 'Notebook contains final verification message')
check('FINAL RESULTS FILE TO SEND: Jaida_NLP_Final_Results_20261206_161939_453498.zip' in all_text, 'Notebook final export matches uploaded ZIP filename')
check('Saved figure: final_hatecheck_error_tradeoff.png' in all_text, 'Notebook confirms figure saved')
for condition,hist in history.items():
    for r in hist:
        token=f"{condition}, epoch {r['epoch']}: validation macro-F1 = {float(r['validation_macro_f1']):.4f}"
        check(token in all_text, 'Notebook epoch validation score matches saved history: '+condition+'/'+r['epoch'])

checks_summary={
    'status':'passed', 'total_checks':len(checks), 'exported_files_verified':len(manifest['files']),
    'per_run_artifacts_verified':per_run_artifacts, 'overall_evaluations_recomputed':12,
    'functionality_metric_rows_recomputed':116, 'notebook_code_cells_completed':10,
    'embedded_source_files_matched':len(bundle_files),
    'no_training_or_notebook_execution_performed_in_audit':True,
}
if revision is not None:
    checks_summary.update({'post_execution_documentation_revision_checked':True,
                           'documented_editorial_source_files':len(revision_files),
                           'unchanged_original_export_files':len(manifest['files'])-len(revision_files)})
notes=[
    'The archive preserves predictions and code, not trained weights or raw dataset text. Parameter-state assertions can be checked for internal consistency, not rehashed from omitted weights.',
    'The static source manifest and experiment plan retain their original pre-execution status prose. Actual run statuses, histories, and outputs all establish completion; preserve the original hashes and explain the metadata scope rather than altering these evidence files.',
    'Single seed 42; the notebook records a nondeterministic attention warning. No across-seed uncertainty or statistical superiority claim is justified.',
    'The two full-training runs each skipped two AMP optimizer updates in epoch 1. Successful update counts are 1916 for full variants and 1918 for frozen. The nominal recipe is shared but exact update counts differ as recorded.',
    'HateCheck-informed follow-ups are exploratory. Validation selected checkpoints; source-test and HateCheck scores did not select epochs or thresholds.',
    'The source test was held out from this project\'s additional training, but unknown upstream exposure prevents a guaranteed unseen-data claim.',
    'The common fixed recipe is not a separately optimized hyperparameter search for classifier-only or weighted variants.',
    'Earlier Update 1 numbers are historical and differ slightly from the new control; use new control in ablation comparisons.'
]
if revision is not None:
    notes.insert(0, 'Source acknowledgment text, stored source descriptions, packaging checksums, and the notebook embedded bundle were revised after execution. Historical export and run-contract hashes remain unchanged. The explicit editorial map links those historical identities to current bytes; numerical evidence and retained notebook outputs are checked without rerunning experiments.')
    notes.insert(1, 'Module-body hashes match the pre-edit semantic hashes recorded during the editorial revision, with only first module docstrings excluded. This is a documentation-revision consistency check, not a claim that the edited bytes were the original executed source. The map records original notebook and bundle digests; their original bytes are not included here for a separate rehash.')
report={'summary':checks_summary, 'checks':checks, 'metrics':result,
        'selected_epochs':{c:configs[c].get('selected_epoch') for c in CONDITIONS},
        'training_history':history, 'train_class_weights':weights,
        'environment':configs['released']['contract']['environment'],
        'limitations_and_notes':notes,
        'notebook_sha256':sha(NB_PATH),
        'source_zip_sha256':sha(SOURCE_ZIP) if SOURCE_ZIP is not None else None}
if revision is not None:
    report['editorial_revision']={'map_sha256':sha(REVISION_PATH), **revision}
(OUT/'final_results_audit.json').write_text(json.dumps(report,indent=2)+'\n')
hash_summary=(f"Checked {len(manifest['files'])} historical export entries: {len(manifest['files'])-len(revision_files)} retain their original hashes and sizes, and {len(revision_files)} have exact documented editorial mappings. "
              if revision is not None else f"Verified {len(manifest['files'])} exported file hashes and sizes. ")
lines=['# Independent saved-results audit','',f"All {len(checks)} consistency checks passed. No neural training or notebook execution was performed.",'',
       hash_summary+f"Also verified {per_run_artifacts} per-run artifact hashes, all 12 overall evaluations, 116 functionality rows, exact error-ID exports, and all 20 current embedded notebook-source files.",'',
       '## Measured results','', '| Evaluation | Condition | Epoch | Macro-F1 | Hate recall | FPR | FNR | Accuracy | FP | FN |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for split in ['source_test','hatecheck','validation']:
    for c in CONDITIONS:
        m=result[c][split];ep=configs[c].get('selected_epoch','—')
        lines.append(f"| {split} | {c} | {ep} | {m['macro_f1']:.6f} | {m['recall_hate']:.6f} | {m['fpr']:.6f} | {m['fnr']:.6f} | {m['accuracy']:.6f} | {m['fp']} | {m['fn']} |")
lines+=['','Rates are fractions; multiply by 100 for percent.','', '## Main interpretation','',
        'The full control improves source-test macro-F1 from 0.548210 to 0.810990 while reducing source-test FPR from 56.13% to 14.67%. On HateCheck it reduces FPR from 13.73% to 5.24%, but hate recall falls from 22.63% to 7.02%. Thus source-domain gains do not imply better functional generalization.',
        '',
        'Class weighting modestly changes the tradeoff relative to the full control: source-test recall rises by 3.54 percentage points and FPR rises by 1.66 points; HateCheck recall rises by 2.03 points and FPR rises by 1.12 points. Weighted HateCheck recall remains only 9.05%, below the released checkpoint\'s 22.63%.',
        '',
        'Classifier-only training yields nearly the same HateCheck errors as the full control (60 versus 61 FP, 2380 versus 2383 FN), but much weaker source-test macro-F1 (0.671410 versus 0.810990). These single-seed differences do not establish equivalence or statistical significance.',
        '', '## Selection and parameter checks','',
        '- Full control: epoch 2 selected; validation macro-F1 0.8312388317478673.',
        '- Frozen encoder: epoch 1 selected; validation macro-F1 0.6948058325869311.',
        '- Class weighted: epoch 1 selected; validation macro-F1 0.8180584056827152.',
        '- Frozen encoder records 1,538 trainable classifier parameters; the full variants record all 167,357,954 parameters trainable. Saved frozen encoder hashes are identical before/after; all trained classifier hashes change.',
        '- Class weights independently recompute to 0.723705310819734 for non-hate and 1.617541640312039 for hate; recorded float32 values agree.',
        '', '## Limits and documentation notes','']+[f'- {n}' for n in notes]
(OUT/'final_results_audit.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(checks_summary,indent=2))

