// Render one report of the series (JSON built by build.py) into a paper-style Word document.
// Usage: node render.js C1.json C1_....docx
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType,
  AlignmentType, HeadingLevel, BorderStyle, ShadingType, Footer, Header, PageNumber, LevelFormat,
  TableOfContents, PageBreak, TabStopType, NumberFormat,
} = require("docx");

const [, , contentPath, outPath] = process.argv;
const C = JSON.parse(fs.readFileSync(contentPath, "utf8"));
const base = path.dirname(contentPath);
const FONT = "Times New Roman";
const PAGE_W = 11906, PAGE_H = 16838, MARGIN = 1418;     // A4, 2.5 cm margins
const TEXT_W = PAGE_W - 2 * MARGIN;
const LINE = 300;                                       // 1.25 line spacing
let figNo = 0, tabNo = 0, eqNo = 0;

function runs(parts, extra = {}) {
  const list = typeof parts === "string" ? [parts] : parts;
  return list.map((p) => (typeof p === "string"
    ? new TextRun({ text: p, font: FONT, ...extra })
    : new TextRun({ text: p.t, bold: p.b, italics: p.i, superScript: p.sup, subScript: p.sub, font: FONT, ...extra })));
}

function para(parts, opts = {}) {
  return new Paragraph({ children: runs(parts, opts.run || {}), alignment: opts.align || AlignmentType.JUSTIFIED,
    spacing: { after: opts.after ?? 140, line: opts.line ?? LINE }, indent: opts.indent });
}

function imageSize(file) {
  const b = fs.readFileSync(file);
  if (b.slice(0, 3).toString() === "GIF") return { w: b.readUInt16LE(6), h: b.readUInt16LE(8) };
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

function center(text, size, opts = {}) {
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: opts.before || 0, after: opts.after ?? 120 },
    children: [new TextRun({ text, size, bold: opts.bold, italics: opts.italics, font: FONT })] });
}

// ---------------------------------------------------------------- front matter
const front = [];
front.push(center("", 22, { before: 1200 }));
front.push(center(C.series_label, 22, { after: 160, italics: true }));
front.push(center(C.series_name, 22, { after: 900 }));
front.push(center(C.title, 36, { bold: true, after: 300 }));
front.push(center(C.subtitle, 25, { after: 1100 }));
front.push(center(C.author, 28, { bold: true, after: 160 }));
front.push(center(C.location, 22, { after: 1100 }));
front.push(center(C.date, 22, { after: 120 }));
front.push(center(C.repo, 20, { after: 120, italics: true }));
front.push(new Paragraph({ children: [new PageBreak()] }));
front.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs("Abstract") }));
C.abstract.forEach((p) => front.push(para(p)));
front.push(new Paragraph({ spacing: { before: 200, after: 240 },
  children: [new TextRun({ text: "Keywords: ", bold: true, font: FONT }), new TextRun({ text: C.keywords, font: FONT })] }));
front.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs("Contents") }));
front.push(new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }));

// ---------------------------------------------------------------- main matter
const body = [];
for (const b of C.blocks) {
  if (b.type === "chapter") {
    if (b.newpage) body.push(new Paragraph({ children: [new PageBreak()] }));
    body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(b.text) }));
  } else if (b.type === "note") {
    const bar = { style: BorderStyle.SINGLE, size: 18, color: "1D4E89", space: 8 };
    body.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { before: 120, after: 180, line: 280 },
      indent: { left: 280, right: 160 }, border: { left: bar },
      shading: { type: ShadingType.CLEAR, fill: "EAF1FA", color: "auto" }, children: runs(b.text, { size: 21 }) }));
  } else if (b.type === "h2") body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(b.text) }));
  else if (b.type === "h3") body.push(new Paragraph({ heading: HeadingLevel.HEADING_3, children: runs(b.text) }));
  else if (b.type === "p") body.push(para(b.text));
  else if (b.type === "bullets") b.items.forEach((it) => body.push(new Paragraph({ numbering: { reference: "bul", level: 0 },
    alignment: AlignmentType.JUSTIFIED, spacing: { after: 70, line: LINE }, children: runs(it) })));
  else if (b.type === "numbered") b.items.forEach((it) => body.push(new Paragraph({ numbering: { reference: "num", level: 0, instance: b.instance || 1 },
    alignment: AlignmentType.JUSTIFIED, spacing: { after: 70, line: LINE }, children: runs(it) })));
  else if (b.type === "eq") {
    eqNo += 1;
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 140 },
      tabStops: [{ type: TabStopType.RIGHT, position: TEXT_W }],
      children: [...runs(b.text), new TextRun({ text: `\t(${eqNo})`, font: FONT })] }));
  } else if (b.type === "code") {
    b.lines.forEach((l) => body.push(new Paragraph({ spacing: { after: 0, line: 240 }, indent: { left: 400 },
      children: [new TextRun({ text: l, font: "Courier New", size: 17 })] })));
    body.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
  } else if (b.type === "fig") {
    figNo += 1;
    const file = path.resolve(base, b.path);
    const { w, h } = imageSize(file);
    const width = Math.min(b.width || 600, 600);
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 160, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: file.toLowerCase().endsWith(".gif") ? "gif" : "png", data: fs.readFileSync(file),
        transformation: { width, height: Math.round(width * h / w) },
        altText: { title: `Figure ${figNo}`, description: b.caption, name: `fig${figNo}` } })] }));
    body.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 240, line: 260 },
      children: [new TextRun({ text: `Figure ${figNo}. `, bold: true, font: FONT, size: 20 }), ...runs(b.caption, { size: 20 })] }));
  } else if (b.type === "table") {
    tabNo += 1;
    body.push(new Paragraph({ spacing: { before: 160, after: 80 }, keepNext: true,
      children: [new TextRun({ text: `Table ${tabNo}. `, bold: true, font: FONT, size: 20 }), ...runs(b.caption, { size: 20 })] }));
    const ncol = b.rows[0].length;
    const widths = b.widths || Array(ncol).fill(Math.floor(TEXT_W / ncol));
    const total = widths.reduce((s, x) => s + x, 0);
    const line = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
    const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
    const rows = b.rows.map((r, i) => new TableRow({ tableHeader: i === 0, cantSplit: true, children: r.map((cell, j) => new TableCell({
      width: { size: widths[j], type: WidthType.DXA },
      shading: i === 0 ? { type: ShadingType.CLEAR, fill: "EEEEEE", color: "auto" } : undefined,
      borders: { top: i === 0 ? line : none, bottom: (i === 0 || i === b.rows.length - 1) ? line : none, left: none, right: none },
      margins: { top: 40, bottom: 40, left: 80, right: 80 },
      children: [new Paragraph({ alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
        children: [new TextRun({ text: String(cell), bold: i === 0, font: FONT, size: 19 })] })],
    })) }));
    body.push(new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, rows }));
    body.push(new Paragraph({ spacing: { after: 160 }, children: [] }));
  } else if (b.type === "refs") {
    b.items.forEach((r, k) => body.push(new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 80, line: 260 },
      indent: { left: 560, hanging: 560 }, children: [new TextRun({ text: `[${k + 1}]\t`, font: FONT, size: 20 }), ...runs(r, { size: 20 })] })));
  } else if (b.type === "pagebreak") body.push(new Paragraph({ children: [new PageBreak()] }));
}

const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
  children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] });
const header = new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
  children: [new TextRun({ text: C.running_head, font: FONT, size: 18, italics: true })] })] });
const page = { size: { width: PAGE_W, height: PAGE_H }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } };

const doc = new Document({
  creator: C.author, lastModifiedBy: C.author, title: C.title, description: C.keywords,
  features: { updateFields: true },
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true }, paragraph: { spacing: { before: 360, after: 180 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, italics: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 560, hanging: 280 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 560, hanging: 340 } } } }] },
  ] },
  sections: [
    { properties: { page, pageNumbers: { start: 1, formatType: NumberFormat.LOWER_ROMAN } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) }, children: front },
    { properties: { page, pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } }, headers: { default: header },
      footers: { default: footer }, children: body },
  ],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(outPath, buf); console.log("wrote", outPath); });
