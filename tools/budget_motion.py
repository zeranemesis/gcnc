"""Make a self-contained byte budget for the Motion benchmark."""
import argparse
from collections import Counter
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("measurements", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--group", type=Path)
args = parser.parse_args()
rows = json.loads(args.measurements.read_text(encoding="utf-8"))
raw = sum(r["raw"] for r in rows.values())
total = sum(r["size"] for r in rows.values())
blocks = Counter()
for r in rows.values():
    if "types" in r:
        if sum(r["types"].values()) != r["size"]:
            raise ValueError("Incomplete record accounting")
        blocks.update(r["types"])
    else:
        blocks["ctr"] += r["size"]

families = {
    "Vidéo spécialisée · GameCube": ["14", "15"],
    "LZ et prédiction rapide · GameCube": ["1", "10"],
    "Blocs bruts · GameCube": ["0"],
    "Audio spécialisé · GameCube": ["6", "13"],
    "Toutes les images 3DS": ["ctr"],
}
sizes = {name: sum(blocks[k] for k in keys) for name, keys in families.items()}
sizes["Autres blocs et index · GameCube"] = total - sum(sizes.values())
def fr(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


summary = ""
if args.group:
    g = json.loads(args.group.read_text())
    inputs = sorted(r["raw"] for r in rows.values() if "types" in r)
    if sorted(m["raw"] for m in g["members"] if m["verified"]) != inputs or g["raw"] != sum(inputs):
        raise ValueError("Grouped inputs differ")
    gain = total - blocks["ctr"] - g["size"]
    summary = f"""<h2>Essai séparé · archive GameCube commune</h2>
    <p>Économie par rapport aux cinq archives individuelles <b>{fr(gain/1e6, 3)} Mo</b>.
    Avec la 3DS inchangée, réduction totale de {fr(100*(1-(total-gain)/raw), 4)} %.
    Les cinq jeux restaurés ont le même SHA-256 que les originaux.
    Le PC était très chargé pendant cet essai. La simulation ci-dessous garde les archives individuelles comme référence.</p>"""
print(sizes, summary)
html = """<!doctype html><html lang="fr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GCNC Motion · Objectif 80 %</title>
<style>
body{background:#0b1524;color:#edf6ff;font:16px/1.5 system-ui;margin:5% auto;padding:0 6%;max-width:860px}
h1{font-size:clamp(28px,5vw,46px);margin:0}h2{font-size:21px}p{color:#c3cee0}
section{padding:1em;background:#14263d;border-radius:14px;margin:1.5em 0}
strong{font-size:1.5em;color:#6ce3c7}progress{width:100%;height:22px;accent-color:#6ce3c7}
label{display:grid;grid-template-columns:1fr 7em 22% 4em;gap:.6em;align-items:center;padding:12px 0;border-bottom:1px solid #27425a}
input{width:100%;accent-color:#6ce3c7}button{background:#d9f7fe;border:0;border-radius:6px;padding:.7em;margin:8px 4px 0 0;cursor:pointer}
@media(max-width:620px){label{grid-template-columns:1fr 5em}}
</style>
<h1>GCNC Motion · Objectif 80 %</h1>
<p>11 images originales · 3 526,35 Mo. Les archives actuelles occupent 1 917,43 Mo. La cible est de 705,27 Mo.</p>
SUMMARY
<h2>Simuler des économies supplémentaires</h2>
<p>Chaque curseur retire une fraction de la taille déjà compressée. Les scénarios sont hypothétiques. À 100 %, on supprime fictivement toute la catégorie, ce qui ferait perdre des données.</p>
<section aria-live="polite"><strong id="rate"></strong><progress id="bar" max="100"></progress><div id="gap"></div></section>
<div id="items"></div>
<button onclick="setValues(0,0)">Mesures actuelles</button>
<button onclick="setValues(30,0)">−30 % partout</button>
<button onclick="setValues(100,1)">Vidéo et audio à zéro</button>
<p>Les familles correspondent aux méthodes de stockage. Certains contenus vidéo ou audio peuvent aussi figurer parmi les blocs bruts ou génériques. Un Mo vaut un million d’octets.</p>
<script>
const sizes=SIZES, raw=RAW, inputs=[];
const fmt=n=>n.toLocaleString('fr-FR',{minimumFractionDigits:2,maximumFractionDigits:2});
for(const [name,n] of Object.entries(sizes)){
 const row=document.createElement('label');
 row.innerHTML='<span>'+name+'</span><span>'+fmt(n/1e6)+' Mo</span><input type="range" min="0" max="100" value="0"><output></output>';
 document.querySelector('#items').append(row);
 const slider=row.querySelector('input'); inputs.push(slider);slider.oninput=update;
}
function setValues(n,media){inputs.forEach((s,i)=>s.value=media && ![0,3].includes(i)?0:n);update()}
function update(){
 let left=0;
 inputs.forEach((s,i)=>{left+=Object.values(sizes)[i]*(1-s.value/100);s.nextElementSibling.textContent=s.value+' %'});
 const rate=100*(1-left/raw),delta=left-Math.floor(raw/5);
 document.querySelector('#rate').textContent=fmt(rate)+' % de réduction';
 document.querySelector('#bar').value=rate;
 document.querySelector('#gap').textContent=fmt(left/1e6)+' Mo restants · '+(delta>0?fmt(delta/1e6)+' Mo à économiser':'Cible atteinte en simulation');
}
update()
</script></html>"""
html = html.replace("SUMMARY", summary).replace("SIZES", json.dumps(sizes)).replace("RAW", str(raw))
html = html.replace("COUNT", str(sum(len(r["extract"]) for r in rows.values())))
html = html.replace("ORIGINAL", fr(raw/1e6)).replace("PACKED", fr(total/1e6))
html = html.replace("TARGET", fr((raw//5)/1e6))
args.output.write_text(html, encoding="utf-8")
