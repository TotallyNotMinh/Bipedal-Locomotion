"""Build an offline viewer (slides.html) from the deck sources exported from the
Claude slides artifact (https://claude.ai/artifact/3DmLLa8rfzYjHRJZ56GZ5z).

    python docs/presentation/build.py            # -> docs/presentation/slides.html

Open slides.html in a browser: Left/Right (or Space) to move, F for fullscreen,
N to show speaker notes. Videos play when their slide is shown. Add
``#print`` to the URL to see every slide stacked with poster frames instead of
videos, or ``#print3`` for slide 3 alone (used by render_pdf.py).
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "source"

BLOBS = {
    "d27e228797b8deef0a9c9f934d5e50be": "assets/cover.jpg",
    "11a82a7e1a790844ef82b4fa24a24407": "assets/survival.png",
    "250dd8b5774620e3874fe99558399ca4": "assets/gait.jpg",
    "e22dec4c57e3b529563df8285064b9fe": "assets/slippery.jpg",
    "f9a97ff98155e615cd5ccc2f0d3b2c7b": "assets/push.jpg",
    "606856c23c61e7c384d55707bb8cf8b1": "assets/run.jpg",
    "25a7778ab4f8951f79a455219b08700c": "assets/gait.mp4",
    "236c8d2bd34bbd17887a3c9dc1fe8908": "assets/slippery.mp4",
    "4ba666c4476fdf4af3346a513a7ed178": "assets/push.mp4",
    "9fdc36805cd2785d3b5626cf7cc8cf99": "assets/run.mp4",
}

VIEWER_CSS = """
html,body{margin:0;height:100%;background:#000;overflow:hidden;}
#stage{position:absolute;left:50%;top:50%;width:1920px;height:1080px;transform-origin:0 0;}
#stage>section{position:absolute;inset:0;width:1920px;height:1080px;visibility:hidden;}
#stage>section.active{visibility:visible;}
section aside{display:none;}
body.notes section.active aside{display:block;position:absolute;left:0;right:0;bottom:0;
  background:rgba(0,0,0,.85);color:#fff;font:26px/1.4 Inter,Arial,sans-serif;padding:24px 48px;z-index:9;}
img.media,video.media{display:block;}
.fragment{opacity:1;}
table{border-collapse:collapse;}
th{text-align:left;font-weight:600;padding:14px 16px;border-bottom:3px solid var(--dark);}
td{padding:14px 16px;border-bottom:1px solid var(--line);}
.dark th{border-bottom-color:var(--light);} .dark td{border-bottom-color:#33445A;}
body.print *{animation:none!important;transition:none!important;}
body.print{overflow:visible;height:auto;}
body.print #stage{position:static;transform:none!important;width:1920px;height:auto;}
body.print #stage>section{position:relative;visibility:visible;margin:0;}
"""

VIEWER_JS = """
const stage=document.getElementById('stage');
const slides=[...stage.children];
const print=location.hash.startsWith('#print');
const only=parseInt(location.hash.slice(6));
let cur=0;
function fit(){if(print)return;const s=Math.min(innerWidth/1920,innerHeight/1080);
  stage.style.transform=`scale(${s}) translate(-50%,-50%)`;}
function show(i){cur=Math.max(0,Math.min(slides.length-1,i));
  slides.forEach((el,k)=>{el.classList.toggle('active',k===cur);
    el.querySelectorAll('video').forEach(v=>{if(k===cur){v.currentTime=0;v.play().catch(()=>{});}else v.pause();});});
  history.replaceState(null,'','#'+(cur+1));}
if(print){document.body.classList.add('print');
  slides.forEach(el=>el.querySelectorAll('video').forEach(v=>{const im=document.createElement('img');
    im.src=v.poster;im.className=v.className;im.style.cssText=v.style.cssText;v.replaceWith(im);}));
  if(only)slides.forEach((el,k)=>{if(k!==only-1)el.style.cssText+=';position:absolute;left:-4000px;visibility:hidden;';});}
else{addEventListener('resize',fit);fit();
  show((parseInt(location.hash.slice(1))||1)-1);
  addEventListener('keydown',e=>{
    if(['ArrowRight','PageDown',' ','Enter'].includes(e.key))show(cur+1);
    else if(['ArrowLeft','PageUp','Backspace'].includes(e.key))show(cur-1);
    else if(e.key==='Home')show(0);else if(e.key==='End')show(slides.length-1);
    else if(e.key==='n'||e.key==='N')document.body.classList.toggle('notes');
    else if(e.key==='f'||e.key==='F')document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();});
  addEventListener('click',e=>{if(e.target.tagName!=='VIDEO')show(cur+(e.clientX<innerWidth/3?-1:1));});}
"""


def localize(html: str) -> str:
    def blob(m):
        return BLOBS[m.group(1)]
    html = re.sub(r"/_blob/([0-9a-f]{32})", blob, html)

    # <img ... data-video="X" ...> -> <video poster=img src=X muted loop playsinline>
    def to_video(m):
        tag = m.group(0)
        src = re.search(r'\ssrc="([^"]+)"', tag).group(1)
        vid = re.search(r'data-video="([^"]+)"', tag).group(1)
        rest = re.sub(r'\s(src|data-video|alt)="[^"]*"', "", tag[4:].rstrip(">").rstrip("/"))
        return f'<video poster="{src}" src="{vid}" muted loop playsinline preload="auto"{rest}></video>'
    return re.sub(r"<img\b[^>]*data-video=\"[^\"]+\"[^>]*>", to_video, html)


def main():
    deck = json.loads((SRC / "deck.json").read_text())
    fonts = "\n".join(f'<link rel="stylesheet" href="{f["href"]}">' for f in deck["faces"].values())
    body = "\n".join(localize((SRC / "slides" / f"{sid}.html").read_text()) for sid in deck["order"])
    out = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{deck['title']}</title>
{fonts}
<style>{(SRC / 'deck.css').read_text()}</style>
<style>{VIEWER_CSS}</style>
</head><body>
<div id="stage">
{body}
</div>
<script>{VIEWER_JS}</script>
</body></html>
"""
    (HERE / "slides.html").write_text(out)
    print(f"wrote {HERE / 'slides.html'} ({len(deck['order'])} slides)")


if __name__ == "__main__":
    main()
