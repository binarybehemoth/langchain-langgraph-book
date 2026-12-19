// The browser's side of 38.7 (not run for the book: needs a page).
const out = document.querySelector("#answer");
const source = new EventSource("/chat?order=LL-12006");
source.addEventListener("token",
  (e) => { out.textContent += JSON.parse(e.data); });
for (const name of ["done", "failed"])
  source.addEventListener(name, (e) => {
    source.close();               // or it reconnects: a new run
    if (name === "failed") out.textContent = JSON.parse(e.data);
  });
