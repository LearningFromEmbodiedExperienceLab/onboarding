(function () {
  "use strict";

  const shooting = document.getElementById("transcription-demo");
  const joint = document.getElementById("joint-demo");
  const blue = "#185fbf", orange = "#b25306", green = "#00765b", red = "#b02a37";

  // Both plots have four intervals. A horizontal coordinate of 1.5 means
  // halfway through the second interval, regardless of the move duration.
  function plot(root, duration, rows) {
    const svg = root.querySelector("svg");
    const width = svg.clientWidth;
    const x = (step) => 44 + step * (width - 68) / 4;
    const height = 140;
    svg.setAttribute("height", rows.length * height + 32);
    let html = "";
    function label(px, py, text, anchor = "start", bold = false) {
      html += `<text x="${px}" y="${py}" text-anchor="${anchor}" fill="#34495e"
        font-size="${bold ? 14 : 12}" font-weight="${bold ? 600 : 400}">${text}</text>`;
    }
    rows.forEach(({ name, ticks, lines }, index) => {
      const top = index * height + 30;
      const y = (v) => top + 96 * (ticks.at(-1) - v) / (ticks.at(-1) - ticks[0]);
      label(0, top - 12, name, "start", true);
      html += `<rect x="${x(0)}" y="${top}" width="${x(4) - x(0)}" height="96" fill="white"/>`;
      for (let k = 0; k <= 4; k++) {
        html += `<path d="M${x(k)} ${top}v96" stroke="#dce3eb"/>`;
        if (index === rows.length - 1) {
          label(x(k), top + 115, Number((duration * k / 4).toFixed(4)), "middle");
        }
      }
      for (const v of ticks) {
        html += `<path d="M${x(0)} ${y(v)}H${x(4)}" stroke="${v === 0 ? "#a3b3c2" : "#dce3eb"}"/>`;
        label(x(0) - 7, y(v) + 4, Number(v.toFixed(2)), "end");
      }
      for (const [points, color, dash = "none"] of lines) {
        const path = points.map(([k, v]) => x(k) + "," + y(v)).join(" ");
        html += `<polyline points="${path}" fill="none" stroke="${color}"
          stroke-width="2.5" stroke-dasharray="${dash}" stroke-linejoin="round"/>`;
      }
    });
    label(x(2), rows.length * height + 25, "Time (s)", "middle");
    svg.innerHTML = html;
  }

  function drawShooting() {
    const torque = shooting.querySelector("input").valueAsNumber;
    shooting.querySelector("output").value = torque.toFixed(1) + " N·m";
    const delta = (torque - 4) / 4;
    const first = [[0, 0], [1, 1 + delta], [2, 2 + delta]];
    const second = [[2, 2], [3, 1], [4, 0]];
    const ticks = [-1, 0, 1, 2, 3];
    plot(shooting, 1, [
      { name: "Single shooting", ticks, lines: [
        [[...first, [3, 1 + delta], [4, delta]], blue],
      ] },
      { name: "Multiple shooting", ticks, lines: [
        [first, blue], [second, blue], [[first[2], second[0]], red, "3 2"],
      ] },
      { name: "Direct collocation", ticks, lines: [
        [[[0, 0], [1, 1], ...second], blue],
        // Required slope through the midpoint of the first segment.
        [[[0, -delta / 2], [1, 1 + delta / 2]], orange, "6 4"],
      ] },
    ]);
    shooting.querySelector("[aria-live]").textContent =
      `Final velocity with one shot is ${delta.toFixed(2)} rad/s. ` +
      `The gap between shots is ${Math.abs(delta).toFixed(2)} rad/s. ` +
      `The dashed orange line shows the required slope of ${torque.toFixed(1)} rad/s².`;
  }

  function drawJoint() {
    const limit = document.getElementById("torque-limit").valueAsNumber;
    const T = document.getElementById("move-time").valueAsNumber;
    joint.querySelector('output[for="torque-limit"]').value = limit.toFixed(1) + " N·m";
    joint.querySelector('output[for="move-time"]').value = T.toFixed(2) + " s";

    // Symmetry gives [a, b, -b, -a]. The endpoint requires 3a + b = 16/T².
    // Minimizing a² + b² on this line gives a = 4.8/T² before imposing bounds.
    const free = 4.8 / T ** 2;
    const a = Math.min(limit, free);
    const b = 16 / T ** 2 - 3 * a;
    const feasible = limit * T ** 2 >= 4 - 1e-12;
    const cap = Math.max(limit, 6 / T ** 2);
    const rows = [
      { name: "Position (rad)", ticks: [0, 0.5, 1], lines: [] },
      { name: "Velocity (rad/s)", ticks: [0, 1 / T, 2 / T], lines: [] },
      { name: "Torque (N·m)", ticks: [-cap, 0, cap], lines: [] },
    ];

    function curve(torques, color, dash) {
      const samples = [];
      let q = 0, v = 0;
      for (let k = 0; k < 4; k++) {
        // Keep both endpoints so a torque change draws a vertical step.
        for (let i = 0; i <= 24; i++) {
          const step = k + i / 24;
          const s = step / 4;
          const dt = T * i / 96;
          if (torques) {
            const tau = torques[k];
            samples.push([step, q + dt * v + 0.5 * dt ** 2 * tau, v + dt * tau, tau]);
          } else {
            samples.push([step, 3 * s ** 2 - 2 * s ** 3, 6 * s * (1 - s) / T, (6 - 12 * s) / T ** 2]);
          }
        }
        [, q, v] = samples.at(-1);
      }
      rows.forEach((row, i) => row.lines.push([samples.map((p) => [p[0], p[i + 1]]), color, dash]));
    }

    if (feasible) curve([a, b, -b, -a], green);
    curve([free, free / 3, -free / 3, -free], blue, "8 5");
    curve(null, orange, "3 3");
    for (const bound of [-limit, limit]) {
      rows[2].lines.push([[[0, bound], [4, bound]], red, "2 6"]);
    }
    plot(joint, T, rows);
    const status = joint.querySelector("[aria-live]");
    status.style.color = feasible ? green : red;
    status.textContent = feasible
      ? `${limit > free ? "Limit inactive" : "Limit active"} · Torques [${[a, b, -b, -a].map((t) => t.toFixed(2)).join(", ")}] N·m`
      : `Infeasible · Maximum travel ${(limit * T ** 2 / 4).toFixed(3)} rad. Increase time or torque.`;
  }

  shooting.addEventListener("input", drawShooting);
  joint.addEventListener("input", drawJoint);
  window.addEventListener("resize", drawShooting);
  window.addEventListener("resize", drawJoint);
  drawShooting();
  drawJoint();
})();
