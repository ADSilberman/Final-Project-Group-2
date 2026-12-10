// The topological autoencoder figure of the individual report. The report imports `diagram`; compiled on
// its own, this file renders only the diagram, at the report's text width, for the group report:
//   typst compile --format png --ppi 200 architecture.typ architecture.png      (from this folder)

#let diagram = {
  set par(justify: false)
  let gray = luma(140)
  let node(title, body, dashed: false, fill: none) = rect(width: 100%, inset: 5pt, radius: 3pt, fill: fill,
    stroke: if dashed { (paint: gray, thickness: 0.6pt, dash: "dashed") } else { 0.6pt + gray })[
    #align(center)[#text(9pt, weight: "bold")[#title] \ #text(8.5pt)[#body]]]
  let down(label) = align(center)[#text(8pt, fill: luma(90))[$arrow.b$ #label]]
  grid(columns: (1fr,) * 6, column-gutter: 6pt, row-gutter: 3pt, align: center + horizon,
    grid.cell(colspan: 6, box(width: 45%, node[Medical note][median 387 words])),
    grid.cell(colspan: 3, down[]), grid.cell(colspan: 3, down[]),
    grid.cell(colspan: 3, node[Text input][TF-IDF, 20,000 word unigrams and bigrams]),
    grid.cell(colspan: 3, node(dashed: true)[Topology input][point cloud, GUDHI persistence, 277 features]),
    grid.cell(colspan: 3, down[dropout on input words]), grid.cell(colspan: 3, down[zeroed for 20% of notes]),
    grid.cell(colspan: 3, node[Text encoder][$20000 -> 512 -> 128$]),
    grid.cell(colspan: 3, node(dashed: true)[Topology encoder][$277 -> 64 -> 32$]),
    grid.cell(colspan: 3, down[]), grid.cell(colspan: 3, down[]),
    grid.cell(colspan: 6, box(width: 80%, node(fill: rgb("#e3eefb"))[Latent code $z$][32 or 64 numbers,
      L1 penalty])),
    grid.cell(colspan: 2, down[]), grid.cell(colspan: 2, down[]), grid.cell(colspan: 2, down[]),
    grid.cell(colspan: 2, node[Text decoder][$z -> 512 -> 20000$, cross-entropy]),
    grid.cell(colspan: 2, node(dashed: true)[Topology decoder][$z -> 64 -> 277$, squared error]),
    grid.cell(colspan: 2, node[Classifier head][$z -> 21$ specialties, cross-entropy]),
  )
}

// Only used when this file is compiled on its own; importing it takes just `diagram`.
#set page(width: 6.5in + 16pt, height: auto, margin: 8pt, fill: white)
#set text(size: 11pt)
#diagram
