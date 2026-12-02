(() => {
  const button = document.getElementById('copy-citation');
  const citation = document.getElementById('bibtex');
  const feedback = document.getElementById('citation-feedback');
  button.hidden = false;

  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(citation.textContent);
      citation.classList.remove('selectable-format');
      feedback.textContent = 'Copied.';
    } catch {
      const details = citation.closest('details');
      if (details) details.open = true;
      citation.classList.add('selectable-format');
      citation.closest('pre').focus();
      const range = document.createRange();
      range.selectNodeContents(citation);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      feedback.textContent = 'Citation selected. Use your device’s Copy command.';
    }
  });
})();
