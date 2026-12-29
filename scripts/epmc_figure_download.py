"""Downloads the candidate figures at full resolution and prepares the contact sheets.
Usage: python3 -I epmc_figure_download.py CANDIDATES.csv OUTDIR [--only pmcid,pmcid] [--sheets]
Expected columns: pat,pmcid,doi,year,journal,label,hrefs,caption"""
import csv, os, re, sys, time, urllib.request, urllib.parse, html, json
UA = "SOW-RES dataset research"
def get(url, tries=2):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=90) as r: return r.read(), r.headers.get("Content-Type", "")
        except Exception as e:
            err = e; time.sleep(2)
    return None, str(err)[:80]
PLOS = {"pone": "plosone", "ppat": "plospathogens", "pgen": "plosgenetics", "pbio": "plosbiology", "pcbi": "ploscompbiol", "pntd": "plosntds"}
page_cache = {}
def fig_num(label):
    m = re.search(r"(\d+)", label or ""); return int(m.group(1)) if m else None
def resolve(doi, label, hrefs):
    """Returns a list of URLs to try, in order."""
    doi = doi or ""; n = fig_num(label); urls = []
    g = [h for h in hrefs if h and re.search(r"g\d{3}|fig", h, re.I)]
    base = re.sub(r"\.(jpg|png|gif|tif|tiff|webp)$", "", g[0], flags=re.I) if g else None
    if doi.startswith("10.3390") and base:
        jr = base.split("-")[0]; art = "-".join(base.split("-")[:3])
        urls += [f"https://mdpi-res.com/{jr}/{art}/article_deploy/html/images/{base}.png", f"https://mdpi-res.com/{jr}/{art}/article_deploy/html/images/{base}.jpg"]
    elif doi.startswith("10.1371") and n:
        m = re.search(r"journal\.(\w+)\.(\d+)", doi)
        if m: urls.append(f"https://journals.plos.org/{PLOS.get(m.group(1), 'plosone')}/article/figure/image?size=large&id={doi}.g{n:03d}")
    elif doi.startswith("10.3389") and n:
        if doi not in page_cache:
            b, _ = get(f"https://www.frontiersin.org/articles/{doi}/full"); page_cache[doi] = sorted(set(re.findall(r'https://www\.frontiersin\.org/files/Articles/[^"\' ]+?-g\d{3}\.(?:jpg|png)', (b or b"").decode(errors="replace"))))
        urls += [u for u in page_cache[doi] if re.search(rf"-g{n:03d}\.", u)]
        if not urls and page_cache[doi]:  # the page embeds only the first figure: derive the others from the same pattern
            urls += [re.sub(r"-g\d{3}\.", f"-g{n:03d}.", page_cache[doi][0])]
    elif (doi.startswith("10.1186") or doi.startswith("10.1007") or doi.startswith("10.1038") or doi.startswith("10.1057")) and n:
        if doi not in page_cache:
            pg = f"https://www.nature.com/articles/{doi.split('/',1)[1]}" if doi.startswith("10.1038") else f"https://link.springer.com/article/{doi}"
            b, _ = get(pg); found = sorted(set(re.findall(r'https://media\.springernature\.com/[^"\' ]+?/MediaObjects/[^"\' ]+?_Fig\d+_HTML\.(?:png|jpg)', (b or b"").decode(errors="replace"))))
            ms = re.match(r"s(\d+)-(\d+)-(\d+)", doi.split("/", 1)[1]); yr = (ms.group(2) if len(ms.group(2)) == 4 else "2" + ms.group(2)) if ms else ""; own = f"{ms.group(1)}_{yr}_{int(ms.group(3))}_" if ms else ""
            found = [u for u in found if (own in u if own else True)]  # only the figures of the article, not of related articles
            page_cache[doi] = [re.sub(r"springernature\.com/[^/]+/", "springernature.com/full/", u) for u in found]
        urls += [u for u in page_cache[doi] if re.search(rf"_Fig{n}_HTML", u)]
    return list(dict.fromkeys(urls))
if __name__ == "__main__":
    cand, out = sys.argv[1], sys.argv[2]; only = None; sheets = "--sheets" in sys.argv
    if "--only" in sys.argv: only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    os.makedirs(out, exist_ok=True); log = open(f"{out}/download_log.csv", "a", newline=""); w = csv.writer(log)
    rows = list(csv.DictReader(open(cand)))
    done = 0; manual = []
    for r in rows:
        if only and r["pmcid"] not in only: continue
        hrefs = r["hrefs"].split(";"); n = fig_num(r["label"])
        dest_dir = f"{out}/{r['pat']}"; os.makedirs(dest_dir, exist_ok=True)
        stem = f"{r['pmcid']}_fig{n if n else 'x'}"
        if any(f.startswith(stem + ".") for f in os.listdir(dest_dir)): continue
        urls = resolve(r["doi"], r["label"], hrefs); ok = False
        for u in urls:
            b, ct = get(u)
            if b and ct.startswith("image/") and len(b) > 20000:
                ext = "png" if "png" in ct else "jpg"
                open(f"{dest_dir}/{stem}.{ext}", "wb").write(b); w.writerow([r["pat"], r["pmcid"], r["doi"], r["label"], u, len(b), "ok"]); ok = True; done += 1; break
            time.sleep(0.3)
        if not ok:
            w.writerow([r["pat"], r["pmcid"], r["doi"], r["label"], ";".join(urls), 0, "manual" if not urls else "failed"]); manual.append((r["pat"], r["pmcid"], r["doi"], r["label"]))
        time.sleep(0.4)
    log.close(); print("downloaded", done, "not downloaded", len(manual))
    if sheets:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.load_default()
        for pat in sorted(set(r["pat"] for r in rows)):
            d = f"{out}/{pat}"
            if not os.path.isdir(d): continue
            files = sorted(f for f in os.listdir(d) if re.search(r"\.(png|jpg)$", f)); caps = {f"{r['pmcid']}_fig{fig_num(r['label'])}": r["caption"] for r in rows}
            W, TH, PER = 700, 520, 6
            for yes in range(0, len(files), PER):
                sheet = Image.new("RGB", (W * 3, TH * 2), "white"); dr = ImageDraw.Draw(sheet)
                for k, f in enumerate(files[yes:yes + PER]):
                    try: im = Image.open(f"{d}/{f}").convert("RGB")
                    except Exception: continue
                    im.thumbnail((W - 10, TH - 90)); x = (k % 3) * W + 5; y = (k // 3) * TH + 5
                    sheet.paste(im, (x, y)); cap = caps.get(f.rsplit(".", 1)[0], "")
                    dr.text((x, y + TH - 85), f"[{yes + k + 1}] {f}  {im.size}", fill="black", font=font)
                    for li, chunk in enumerate([cap[i:i + 110] for i in range(0, min(len(cap), 440), 110)]):
                        dr.text((x, y + TH - 70 + 13 * li), chunk, fill="black", font=font)
                os.makedirs(f"{out}/sheets", exist_ok=True); sheet.save(f"{out}/sheets/{pat}_{yes // PER + 1:02d}.jpg", quality=80)
        print("sheets in", f"{out}/sheets")
