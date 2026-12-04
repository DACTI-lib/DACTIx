// Renders the math that pymdownx.arithmatex marks: \( ... \) inline and
// \[ ... \] displayed, on every page load (also under instant navigation).
document$.subscribe(({ body }) => {
  renderMathInElement(body, {
    delimiters: [
      { left: "\\(", right: "\\)", display: false },
      { left: "\\[", right: "\\]", display: true }
    ],
    throwOnError: false
  });
});
