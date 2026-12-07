document.getElementById("copy-code").addEventListener("click", async (e) => {
  const text = document.getElementById("command").textContent;
  try {
    await navigator.clipboard.writeText(text);
    e.target.textContent = "Copied";
    document.getElementById("copy-status").textContent = "Command copied.";
    setTimeout(() => (e.target.textContent = "Copy"), 1800);
  } catch {
    const range = document.createRange();
    range.selectNodeContents(document.getElementById("command"));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    document.getElementById("copy-status").textContent =
      "Command selected. Use your browser copy command.";
    e.target.textContent = "Selected";
  }
});
