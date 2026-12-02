window.spectraPing?.("demo");
const exchange = document.querySelector("#exchange");
for (const button of document.querySelectorAll("[data-start]")) {
  button.addEventListener("click", () => {
    exchange.currentTime = Number(button.dataset.start);
    exchange.play().catch(() => exchange.focus());
  });
}
