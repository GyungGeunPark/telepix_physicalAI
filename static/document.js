// A local reader for the project README/report. All text, including raw HTML,
// is treated as text. Only links to the documented assets become hyperlinks.
const name = location.pathname.slice("/reader/".length);
const raw = "/docs/" + name;
const root = document.querySelector("#document");
document.querySelector("#raw").href = raw;
function node(t) {
  return document.createElement(t);
}
function href(s) {
  if (s === "docs/docker.md") return "/reader/docs/docker.md";
  if (s === "../README.md") return "/reader/README.md";
  if (/^reports\/[^/]+\.(md|zip|csv|pdf)$/.test(s)) return "/docs/" + s;
  if (/^https?:\/\//.test(s) || s.startsWith("#")) return s;
  return /^\/lab(\?lang=(ko|en))?(#[a-z-]+)?$/.test(s) ? s : null;
}

function inline(to, text) {
  const rx = /(\*\*(.+?)\*\*|`([^`]+)`|\[([^\]]+)\]\(([^)]+)\))/g;
  let pos = 0;
  for (const m of text.matchAll(rx)) {
    to.append(document.createTextNode(text.slice(pos, m.index)));
    if (m[2]) {
      const b = node("strong");
      b.textContent = m[2];
      to.append(b);
    } else if (m[3]) {
      const c = node("code");
      c.textContent = m[3];
      to.append(c);
    } else {
      const addr = href(m[5]);
      const a = node(addr ? "a" : "span");
      if (addr) a.href = addr;
      a.textContent = m[4];
      to.append(a);
    }
    pos = m.index + m[0].length;
  }
  to.append(document.createTextNode(text.slice(pos)));
}
function display(text) {
  const lines = text.split(/\r?\n/);
  root.replaceChildren();
  for (let i = 0; i < lines.length; ) {
    const s = lines[i].trim();
    i++;
    if (!s) continue;
    if (s.startsWith("```")) {
      const code = [];
      while (i < lines.length && !lines[i].trim().startsWith("```"))
        code.push(lines[i++]);
      i++;
      const pre = node("pre");
      pre.textContent = code.join("\n");
      root.append(pre);
      continue;
    }
    const picture = s.match(/^!\[([^\]]*)\]\(([^)]+)\)$/);
    if (picture) {
      const addr = href(picture[2]);
      if (addr) {
        const figure = node("figure"),
          im = node("img");
        im.src = addr;
        im.alt = picture[1];
        figure.append(im);
        if (picture[1]) {
          const cap = node("figcaption");
          cap.textContent = picture[1];
          figure.append(cap);
        }
        root.append(figure);
      }
      continue;
    }
    const heading = s.match(/^(#{1,6})\s+(.*)/);
    if (heading) {
      const h = node("h" + heading[1].length);
      inline(h, heading[2]);
      root.append(h);
      if (heading[1] === "#") document.title = heading[2] + " · TelePIX";
      continue;
    }
    if (s.startsWith("|")) {
      const rows = [s];
      while (i < lines.length && lines[i].trim().startsWith("|"))
        rows.push(lines[i++].trim());
      const box = node("div");
      box.className = "doc-table";
      const table = node("table");
      rows
        .filter((r) => !/^\|?[\s|:\-]+\|?$/.test(r))
        .forEach((row, idx) => {
          const tr = node("tr");
          for (const cell of row.replace(/^\||\|$/g, "").split("|")) {
            const td = node(idx ? "td" : "th");
            inline(td, cell.trim());
            tr.append(td);
          }
          table.append(tr);
        });
      box.append(table);
      root.append(box);
      continue;
    }
    if (/^([-*]|\d+\.)\s+/.test(s)) {
      const ordered = /^\d/.test(s);
      const list = node(ordered ? "ol" : "ul");
      const rx = ordered ? /^\d+\.\s+/ : /^[-*]\s+/;
      let val = s;
      while (true) {
        const li = node("li");
        inline(li, val.replace(rx, ""));
        list.append(li);
        if (i >= lines.length || !rx.test(lines[i].trim())) break;
        val = lines[i++].trim();
      }
      root.append(list);
      continue;
    }
    const p = node("p");
    inline(p, s);
    root.append(p);
  }
}
try {
  const response = await fetch(raw);
  if (!response.ok) throw Error();
  display(await response.text());
} catch {
  root.textContent = "문서를 아직 사용할 수 없습니다.";
}
