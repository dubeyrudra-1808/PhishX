const $ = (id) => document.getElementById(id);

const VERDICTS = {
  phishing: ["Likely phishing", "Do not open this link or enter any details on it."],
  suspicious: ["Suspicious", "Be careful. Check who sent it, and reach the site another way if you can."],
  safe: ["No warning signs", "The address looks ordinary. That does not prove the page is safe."],
};

// All server text goes through textContent, never innerHTML: a checked link is hostile input.
function show(result) {
  const [title, advice] = VERDICTS[result.verdict];
  $("result").dataset.verdict = result.verdict;
  $("verdict").textContent = title;
  $("advice").textContent = advice;
  $("checked").textContent = result.checked;
  $("reasons").replaceChildren(
    ...result.reasons.map(({ text, effect }) => {
      const item = document.createElement("li");
      const direction = document.createElement("span");
      direction.className = effect > 0 ? "up" : "down";
      direction.textContent = effect > 0 ? "Raises risk" : "Lowers risk";
      item.append(direction, text);
      return item;
    }),
  );
  $("result").hidden = false;
  $("verdict").focus();
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("submit").disabled = true;
  $("result").hidden = true;
  $("status").textContent = "Checking…";
  try {
    const response = await fetch("/v1/check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: $("url").value }),
    });
    const body = await response.json();
    if (response.ok) {
      $("status").textContent = "";
      show(body);
    } else {
      $("status").textContent = typeof body.detail === "string" ? body.detail : "That link could not be checked.";
    }
  } catch {
    $("status").textContent = "The server could not be reached. Try again.";
  } finally {
    $("submit").disabled = false;
  }
});
