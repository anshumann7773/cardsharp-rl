const ROUNDS = 10;
const SUITS = {
  h: "M50 90C20 66 6 50 6 32A22 22 0 0 1 50 24A22 22 0 0 1 94 32C94 50 80 66 50 90Z",
  d: "M50 4L88 50L50 96L12 50Z",
  s: "M50 6C74 32 94 46 94 64A20 20 0 0 1 56 74Q58 88 68 94H32Q42 88 44 74A20 20 0 0 1 6 64C6 46 26 32 50 6Z",
  c: "M50 6A20 20 0 0 1 66 38A20 20 0 1 1 56 68Q58 86 68 94H32Q42 86 44 68A20 20 0 1 1 34 38A20 20 0 0 1 50 6Z",
};
const SUIT_NAMES = { h: "hearts", d: "diamonds", s: "spades", c: "clubs" };
const RANK_NAMES = { T: "10", J: "jack", Q: "queen", K: "king", A: "ace" };
const VERSIONS = [
  ["before", "Not trained"],
  ["rl", "Learned from rewards"],
  ["rl_think", "Learned from rewards, thinking first"],
  ["explore", "Learned from rewards, kept exploring"],
  ["explore_after", "Shown the moves, then rewards"],
  ["sft_all", "Shown the solver’s moves (the one you play)"],
];
const $ = (id) => document.getElementById(id);

function make(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
}

function card(code, i) {
  if (!code) return make("div", "card empty");
  const [rank, suit] = code;
  const el = make("div", "card" + ("hd".includes(suit) ? " red" : ""));
  el.style.setProperty("--i", i);
  el.setAttribute("role", "img");
  el.setAttribute("aria-label", `${RANK_NAMES[rank] ?? rank} of ${SUIT_NAMES[suit]}`);
  el.innerHTML = `<b>${rank === "T" ? "10" : rank}</b><svg viewBox="0 0 100 100"><path d="${SUITS[suit]}"/></svg>`;
  return el;
}

const [hands, scores] = await Promise.all(["hands.json", "scores.json"].map((f) => fetch(f).then((r) => r.json())));
const wanted = new URLSearchParams(location.search).get("hand");
let match, hand, waiting;

// With nothing to pay, a raise is a bet.
const nameOf = (move) => (move === "raise" && hand.legal.includes("check") && hand.board.length ? "Bet" : move[0].toUpperCase() + move.slice(1));

function tally() {
  $("tally").replaceChildren(...[["You", "you", ""], ["Cardsharp", "ai", " ai"]].flatMap(([name, key, cls]) => {
    const dots = make("dd");
    for (let i = 0; i < ROUNDS; i++) dots.append(make("span", "dot" + (i in match[key] ? (match[key][i] ? " hit" + cls : " miss") : "")));
    dots.setAttribute("aria-label", `${match[key].filter(Boolean).length} of ${match[key].length}`);
    dots.setAttribute("role", "img");
    return [make("dt", "", name), dots];
  }));
}

function start() {
  match = { you: [], ai: [], deck: [] };
  while (match.deck.length < ROUNDS) {
    const n = Math.floor(Math.random() * hands.length);
    if (!match.deck.includes(n)) match.deck.push(n);
  }
  if (wanted in hands) match.deck[0] = +wanted;
  deal();
}

function deal() {
  hand = hands[match.deck[match.you.length]];
  waiting = true;
  tally();
  $("board").replaceChildren(...Array.from({ length: 5 }, (_, i) => card(hand.board[i], i)));
  $("yours").replaceChildren(...hand.you.map((c, i) => card(c, i + hand.board.length)));
  document.querySelector(".cards").classList.remove("deal");
  void document.body.offsetWidth;
  document.querySelector(".cards").classList.add("deal");
  $("story").replaceChildren(...[...hand.story, ["Pot", `${hand.pot} chips`]].flatMap(([a, b]) => [make("span", "", a), make("div", "", b)]));
  $("moves").replaceChildren(...hand.legal.map((move) => {
    const box = make("div", "move"), button = make("button", "", nameOf(move));
    box.dataset.move = move;
    button.onclick = () => choose(move);
    box.append(button);
    return box;
  }));
  $("after").replaceChildren();
}

function choose(move) {
  if (!waiting) return;
  waiting = false;
  match.you.push(move === hand.answer);
  match.ai.push(hand.ai === hand.answer);
  const chips = [["You", move, "var(--ink)"], ["Cardsharp", hand.ai, "var(--red)"], ["Solver", hand.answer, "var(--brass)"]];
  for (const box of $("moves").children) {
    box.firstChild.disabled = true;
    if (box.dataset.move === hand.answer) box.classList.add("right");
    chips.forEach(([who, their, color], i) => {
      if (their !== box.dataset.move) return;
      const chip = make("div", "chip", who);
      chip.style.setProperty("--c", color);
      chip.style.setProperty("--i", i);
      box.append(chip);
    });
  }
  tally();
  const done = match.you.length === ROUNDS;
  const next = make("button", "next", done ? "See the result" : "Next hand");
  next.onclick = done ? finish : deal;
  $("after").replaceChildren(make("p", "", verdict(move)), next);
  next.focus({ preventScroll: true });
}

function verdict(move) {
  const you = move === hand.answer, ai = hand.ai === hand.answer;
  const first = you && ai ? "You both found it." : you ? "You found it, Cardsharp didn’t." : ai ? "Cardsharp found it." : "You both missed it.";
  const old = hand.untrained;
  if (!old || !hand.legal.includes(old)) return first;
  return `${first} Before training it would have ${{ fold: "folded", check: "checked", call: "called", raise: nameOf("raise") === "Bet" ? "bet" : "raised" }[old]}.`;
}

function finish() {
  const you = match.you.filter(Boolean).length, ai = match.ai.filter(Boolean).length;
  $("story").replaceChildren();
  const again = make("button", "next", "Play another ten");
  again.onclick = start;
  $("moves").replaceChildren(make("p", "result", you > ai ? `You win, ${you} to ${ai}.` : you < ai ? `Cardsharp wins, ${ai} to ${you}.` : `A draw, ${you} all.`));
  $("after").replaceChildren(make("p", "", "One point for each hand where the move was the solver’s."), again);
  again.focus({ preventScroll: true });
}

addEventListener("keydown", (e) => {
  if (waiting && "123".includes(e.key) && hand.legal[e.key - 1]) choose(hand.legal[e.key - 1]);
});

const bars = VERSIONS.filter(([key]) => key in scores).map(([key, name]) => [name, scores[key], key === "sft_all"]);
$("bars").replaceChildren(...bars.map(([name, value, best]) => {
  const row = make("div", "bar" + (best ? " best" : "")), fill = make("i");
  fill.style.setProperty("--w", `${value * 100}%`);
  row.append(make("span", "", name), make("span", "", `${(value * 100).toFixed(1)}%`), fill);
  return row;
}));
start();
