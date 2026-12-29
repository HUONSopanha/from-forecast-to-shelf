from pathlib import Path
import csv, re, hashlib, json
ROOT=Path(__file__).parents[1]
def test_required_files_and_png():
    for p in ['reports/final_report.md','reports/slides/final_slides.html','reports/slides/slides_outline.md','reports/figures/07_dashboard_screenshot.png','reports/tables/phase4_number_traceability.csv']:
        q=ROOT/p; assert q.exists() and q.stat().st_size>100
    assert (ROOT/'reports/figures/07_dashboard_screenshot.png').read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'
def test_exactly_ten_slides_and_offline():
    h=(ROOT/'reports/slides/final_slides.html').read_text(encoding='utf8')
    assert len(re.findall(r'<section class="slide',h))==10
    assert not re.search(r'https?://|cdn|unpkg|jsdelivr',h,re.I)
def test_mandatory_content():
    for p in ['reports/final_report.md','reports/slides/final_slides.html']:
        t=(ROOT/p).read_text(encoding='utf8')
        for x in ['HEANG Piseth','HANG Muykhorng','HOUN Sopanha','L=3','R=1','$0.05','$1.50','$5.00','CA_1','P90','no real']:
            assert x in t
def test_traceability_rows():
    with (ROOT/'reports/tables/phase4_number_traceability.csv').open(newline='',encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)>=50
    assert {r['slide_or_section'] for r in rows} >= {'report','slide'}
    assert all(r['source_file'].startswith(('reports/tables/','data/processed/','docs/methodology_notes.md')) for r in rows)
    report=(ROOT/'reports/final_report.md').read_text(encoding='utf8')
    slides=(ROOT/'reports/slides/final_slides.html').read_text(encoding='utf8')
    for r in rows:
        text = report if r['slide_or_section']=='report' else slides
        assert r['displayed_value'] in text, f"unshown trace value: {r}"
    sources={r['source_file'] for r in rows}
    assert 'reports/tables/phase2_model_comparison.csv' in sources
    assert 'reports/tables/phase3_policy_summary.csv' in sources

def test_report_embeds_all_required_figures():
    report=(ROOT/'reports/final_report.md').read_text(encoding='utf8')
    for n in range(1,8):
        name=f'{n:02d}_' + ({1:'aggregate_sales_with_splits.png',2:'stl_decomposition_train.png',3:'acf_pacf_train.png',4:'adf_stationarity_top50.png',5:'event_and_snap_effects_train.png',6:'price_effects_train.png',7:'dashboard_screenshot.png'}[n])
        assert f'](figures/{name})' in report

def test_displayed_numbers_match_source_cells():
    rows=list(csv.DictReader((ROOT/'reports/tables/phase4_number_traceability.csv').open(newline='',encoding='utf8')))
    for r in rows:
        p=ROOT/r['source_file']
        if p.suffix=='.csv':
            data=list(csv.DictReader(p.open(newline='',encoding='utf8')))
            if r['row_filter']=='all policies': candidates=data
            elif r['row_filter']=='root': candidates=data
            else:
                parts=r['row_filter'].split('/')
                candidates=[x for x in data if all((x.get(part.split('=')[0]) == part.split('=',1)[1] if '=' in part else part in str(x.values())) for part in parts)]
            assert candidates, f"missing source row: {r}"
            assert r['column_or_key'] in data[0], f"missing source column: {r}"
            vals=[x[r['column_or_key']] for x in candidates]
            shown=r['displayed_value'].replace('−','-').replace('~','').replace('+','').replace(',','').replace('$','').replace('%','')
            if r['metric_label'] not in ('Train/validation/test days',) and shown.replace('.','',1).replace('-','',1).isdigit():
                divisor = 100 if '%' in r['displayed_value'] and r['column_or_key'] != 'lift_pct' else 1
                tol = 0.0051 if '%' in r['displayed_value'] else 0.0006
                assert any(abs(float(v)-float(shown)/divisor) < tol and abs(float(v)-float(r['exact_raw_value'])) < 1e-12 for v in vals), f"raw mismatch: {r} -> {vals}"
        elif p.suffix=='.json':
            obj=json.loads(p.read_text(encoding='utf8'))
            if r['column_or_key'].startswith('derived:'):
                assert sum(obj['splits'][k]['days'] for k in ('train','val','test')) == int(r['exact_raw_value'])
                continue
            if r['row_filter'].startswith('splits.'):
                split=r['row_filter'].split('.')[1].split('|')[0]
                assert r['column_or_key'] in obj['splits'][split]
                if '|' in r['exact_raw_value']:
                    assert '|'.join(str(obj['splits'][s][r['column_or_key']]) for s in ('train','val','test')) == r['exact_raw_value']
                else:
                    assert str(obj['splits'][split][r['column_or_key']]) == r['exact_raw_value']
                continue
            assert r['column_or_key'] in obj, f"missing JSON key: {r}"
            assert str(obj[r['column_or_key']]) == r['exact_raw_value'], f"JSON raw mismatch: {r}"
        else:
            assert p.exists()
            source_text=p.read_text(encoding='utf8')
            section=r['row_filter']
            assert section.startswith(('Section ', 'Sec '))
            secnum=section.removeprefix('Section ').removeprefix('Sec ').strip()
            heading=re.search(rf'^#+\s+{re.escape(secnum)}(?:\.|\s).*$', source_text, re.M)
            assert heading, f'missing cited section: {r}'
            tail=source_text[heading.end():]
            level=len(re.match(r'^#+', heading.group(0)).group(0))
            next_heading=re.search(rf'^#{{1,{level}}}\s+', tail, re.M)
            excerpt=source_text[heading.start():heading.end()+(next_heading.start() if next_heading else len(tail))]
            assert r['column_or_key'] in excerpt, f'missing cited claim in section: {r}'
            assert r['exact_raw_value'] in excerpt or r['displayed_value'] in excerpt, f'missing exact source value: {r}'

def test_every_required_displayed_claim_is_traced():
    def extracted(text, scope):
        text=re.sub(r'<(script|style)\b[^>]*>.*?</\1>', ' ', text, flags=re.I|re.S)
        text=re.sub(r'!\[[^]]*\]\([^)]*\)', ' ', text)
        text=re.sub(r'<[^>]+>', ' ', text)
        text=re.sub(r'\b(?:slide|page)\s+\d+\b', ' ', text, flags=re.I)
        out=set(re.findall(r'(?<![A-Za-z])\$?\+?-?\d[\d,]*(?:\.\d+)?%?(?![A-Za-z])', text))
        out |= set(re.findall(r'\b\d+(?:\.\d+)?/\d+(?:\.\d+)?\b', text))
        return {x for x in out if not re.fullmatch(r'\d{4}-\d\d-\d\d', x) and not (scope=='slide' and x in {'1','2','3','4','5','6','7','8','9','10'})}
    rows=list(csv.DictReader((ROOT/'reports/tables/phase4_number_traceability.csv').open(newline='',encoding='utf8')))
    for scope, path in [('report','reports/final_report.md'),('slide','reports/slides/final_slides.html')]:
        text=(ROOT/path).read_text(encoding='utf8')
        traced={r['displayed_value'] for r in rows if r['slide_or_section']==scope}
        claims=['0.614','0.248','0.385','0.674','0.90','α=0.05','98.85%','2.57%','$4,389.30','21,473','97,050','1,885','28','50']
        if scope=='slide': claims = [x for x in claims if x not in ('1,885','28')] + ['2026-12-29','5']
        for claim in claims:
            assert claim in text, f"expected displayed claim absent: {claim}"
            assert claim in traced, f"untraced displayed claim {scope}: {claim}"

def test_reverse_extracts_all_displayed_numeric_claims():
    rows=list(csv.DictReader((ROOT/'reports/tables/phase4_number_traceability.csv').open(newline='',encoding='utf8')))
    for scope, path in [('report','reports/final_report.md'),('slide','reports/slides/final_slides.html')]:
        text=(ROOT/path).read_text(encoding='utf8')
        text=re.sub(r'<(script|style)\b[^>]*>.*?</\1>', ' ', text, flags=re.I|re.S)
        text=re.sub(r'!\[[^]]*\]\([^)]*\)|<[^>]+>', ' ', text)
        text=re.sub(r'\b(?:slide|page)\s+\d+\b', ' ', text, flags=re.I)
        text=re.sub(r'\b\d{4}-\d\d-\d\d\b', ' ', text)
        claims=set(re.findall(r'(?<![A-Za-z0-9/])[$~+−-]?\d[\d,]*(?:\.\d+)?%?(?![A-Za-z0-9/])', text))
        claims |= set(re.findall(r'\b\d+(?:\.\d+)?/\d+(?:\.\d+)?\b', text))
        def normalize(x):
            return x.replace('−','-').replace('~','').replace('+','').replace(',','').replace('$','')
        claims={normalize(x) for x in claims if normalize(x) not in {'0','1','2','3','4','5','6','7','8','9','10'}}
        traced={r['displayed_value'] for r in rows if r['slide_or_section']==scope}
        traced={normalize(x) for x in traced}
        claims={x for x in claims if not any(t.startswith(x + '.') for t in traced)}
        assert claims <= traced, f'untraced displayed numeric claims: {sorted(claims-traced)}'

def test_phase13_manifest_matches_current_files():
    manifest=list(csv.DictReader((ROOT/'reports/tables/phase13_sha256_manifest.csv').open(newline='',encoding='utf8')))
    assert manifest
    for row in manifest:
        p=ROOT/row['relative_path']; assert p.exists()
        assert hashlib.sha256(p.read_bytes()).hexdigest().upper()==row['sha256']

def test_screenshot_authentic_png_and_phase13_immutability():
    png=(ROOT/'reports/figures/07_dashboard_screenshot.png').read_bytes()
    assert png[:8]==b'\x89PNG\r\n\x1a\n' and len(png)>10000
    assert png[12:16]==b'IHDR'
    protected=['reports/figures/01_aggregate_sales_with_splits.png','reports/figures/02_stl_decomposition_train.png','reports/figures/03_acf_pacf_train.png','reports/figures/04_adf_stationarity_top50.png','reports/figures/05_event_and_snap_effects_train.png','reports/figures/06_price_effects_train.png','reports/tables/phase3_assumptions.json','reports/tables/phase3_policy_summary.csv']
    for rel in protected:
        p=ROOT/rel
        assert p.exists() and p.stat().st_mtime < (ROOT/'reports/final_report.md').stat().st_mtime
        assert p.read_bytes()
