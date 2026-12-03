(() => {
  const byId = (name) => document.getElementById(`replay-${name}`);
  const wind = byId("wind");
  const controller = byId("controller");
  const slider = byId("time");
  const play = byId("play");
  const status = byId("status");
  const canvas = byId("canvas");
  const ctx = canvas.getContext("2d");
  const localFiles = location.protocol === "file:";
  const windConstant = "constant_8ms_270";
  const numeric = new Intl.NumberFormat("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const signed = new Intl.NumberFormat("en-US", { signDisplay: "exceptZero", maximumFractionDigits: 1,
    minimumFractionDigits: 1 });
  const cells = ["T1", "T2", "T3"].map((name) => {
    const row = byId("turbines").insertRow();
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = name;
    row.append(label);
    return [row.insertCell(), row.insertCell(), row.insertCell()];
  });
  const arms = [
    ["shared_reward", "Shared-reward IPPO"],
    ["difference_reward", "Difference-reward IPPO"],
    ["mappo_shared_reward", "Shared-reward MAPPO"],
    ["mappo_difference_reward", "Difference-reward MAPPO"],
  ];
  const baselines = [
    ["floris_lookup", "Static FLORIS lookup"],
    ["greedy_alignment", "Greedy alignment"],
  ];
  const arm = (value) => value.replace(/^(changing|constant)_/, "");
  let layout, active, frame = 0, timer, generation = 0;
  let localReplayData;
  const cached = new Map();
  const total = (values) => values.reduce((sum, value) => sum + value, 0);

  function readReplayJson(name) {
    if (localFiles) {
      // The browser can load a classic script beside the HTML file without using fetch().
      localReplayData ??= new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = "replay/local-data.js";
        script.onload = () => resolve(window.wakeReplayLocalData);
        script.onerror = () => reject(new Error("Could not load local replay data"));
        document.head.append(script);
      });
      return localReplayData.then((data) => {
        if (!data || !Object.hasOwn(data, name)) throw new Error(`Missing replay data: ${name}`);
        return data[name];
      });
    }
    const path = `replay/${name}.json`;
    return fetch(path).then((response) => {
      if (!response.ok) throw new Error(`Could not load ${path}`);
      return response.json();
    });
  }

  function fetchRollout(id) {
    if (!cached.has(id)) {
      const src = `replay/${id}`;
      const image = new Image();
      image.src = `${src}.png`;
      const request = Promise.all([readReplayJson(id), image.decode()])
        .then(([rows]) => ({ rows, image }))
        .catch((error) => { cached.delete(id); throw error; });
      cached.set(id, request);
    }
    return cached.get(id);
  }

  function addControllerGroup(title, entries) {
    const group = document.createElement("optgroup");
    group.label = title;
    for (const [value, label] of entries) group.append(new Option(label, value));
    controller.append(group);
  }

  function setControllers() {
    const previous = controller.value;
    const constant = wind.value === windConstant;
    controller.replaceChildren();
    if (!constant) {
      addControllerGroup("Changing-wind training", arms.map(([id, name]) => [`changing_${id}`, name]));
    }
    addControllerGroup("Constant-wind training", arms.map(([id, name]) => [`constant_${id}`, name]));
    const baselineRegime = constant ? "constant" : "changing";
    addControllerGroup("Baselines", baselines.map(([id, name]) => [`${baselineRegime}_${id}`, name]));
    const available = [...controller.options];
    const choice = available.find((option) => option.value === previous)
      ?? available.find((option) => arm(option.value) === arm(previous));
    if (choice) controller.value = choice.value;
  }

  function pause() {
    window.clearInterval(timer);
    timer = undefined;
    play.innerHTML = '<span aria-hidden="true">▶</span> Play';
  }

  function resetReadouts() {
    for (const id of ["energy", "travel", "power"]) byId(id).textContent = "—";
    for (const row of cells) for (const cell of row) cell.textContent = "—";
    byId("inflow").textContent = "—";
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  async function load() {
    if (!layout) return;
    const current = ++generation;
    const id = `${wind.value}_${controller.value}`;
    const baseline = baselines.some(([name]) => arm(controller.value) === name);
    const training = controller.value.startsWith("changing") ? "Changing" : "Constant";
    byId("context").textContent = baseline ? "Baseline rollout" : `${training}-wind training · seed 0`;
    pause();
    active = undefined;
    slider.disabled = play.disabled = true;
    resetReadouts();
    status.hidden = false;
    status.textContent = "Loading replay…";
    try {
      const next = await fetchRollout(id);
      if (current !== generation) return;
      active = next;
      slider.max = next.rows.length - 1;
      frame = Math.min(frame, Number(slider.max));
      slider.disabled = play.disabled = false;
      status.hidden = true;
      render();
    } catch {
      if (current !== generation) return;
      status.textContent = "This replay could not load. Try choosing another wind or controller.";
    }
  }

  function line(x1, y1, x2, y2, color, weight) {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.lineWidth = weight;
    ctx.strokeStyle = color;
    ctx.stroke();
  }

  function arrow(x1, y1, angle, size, color) {
    const x2 = x1 + Math.cos(angle) * size;
    const y2 = y1 + Math.sin(angle) * size;
    line(x1, y1, x2, y2, color, 1.4);
    for (const wing of [-0.53, 0.53]) {
      line(x2, y2, x2 - 7 * Math.cos(angle + wing), y2 - 7 * Math.sin(angle + wing), color, 1.4);
    }
  }

  function draw() {
    if (!active) return;
    const { width, height } = canvas.getBoundingClientRect();
    if (width < 1 || height < 1) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const [minX, maxX, minY, maxY] = layout.bounds;
    const xOf = (x) => (x - minX) / (maxX - minX) * width;
    const yOf = (y) => (maxY - y) / (maxY - minY) * height;
    const rad = Math.PI / 180;
    const row = active.rows[frame];
    // The saved bounds describe the grid sample centers, not the sprite edges.
    const cellWidth = width / (layout.width - 1);
    const cellHeight = height / (layout.height - 1);
    ctx.drawImage(active.image, 0, frame * layout.height, layout.width, layout.height,
      -cellWidth / 2, -cellHeight / 2, width + cellWidth, height + cellHeight);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "600 11px system-ui, sans-serif";
    ctx.lineCap = "round";

    const windAngle = (row[1] - 270) * rad;
    arrow(10, 18, windAngle, width < 450 ? 31 : 47, "#ddecad");
    ctx.fillStyle = "#ddecad";
    ctx.textAlign = "left";
    ctx.fillText("Wind", width < 450 ? 48 : 65, 18);
    ctx.textAlign = "center";
    ctx.fillStyle = "#e5efe5";
    arrow(width - 17, 42, -Math.PI / 2, 16, "#e5efe5");
    ctx.fillText("N", width - 17, 15);

    const scaleStart = width - xOf(minX + 200) - 9;
    const scaleCenter = (scaleStart + width - 9) / 2;
    const scaleY = height - 12;
    line(scaleStart, scaleY, width - 9, scaleY, "#cfe1dc", 1.5);
    line(scaleStart, scaleY - 3, scaleStart, scaleY + 2, "#cfe1dc", 1);
    line(width - 9, scaleY - 3, width - 9, scaleY + 2, "#cfe1dc", 1);
    ctx.fillText("200 m", scaleCenter, scaleY - 10);

    for (const [index, site] of layout.layout.entries()) {
      const x = xOf(site);
      const y = yOf(0);
      const yaw = row[2 + index] * rad;
      const dx = Math.sin(yaw) * xOf(minX + 63);
      const dy = Math.cos(yaw) * (yOf(-63) - yOf(0));
      line(x - dx, y - dy, x + dx, y + dy, "#091c25", 6);
      line(x - dx, y - dy, x + dx, y + dy, "#f9f8e7", 3);
      ctx.beginPath();
      ctx.arc(x, y, 3.6, 0, 2 * Math.PI);
      ctx.fillStyle = "#ddecad";
      ctx.fill();

      const textY = y + Math.max(dy, 0) + 14;
      ctx.fillStyle = "#091c25e8";
      ctx.fillRect(x - 13, textY - 8, 26, 16);
      ctx.fillStyle = "#f3f6e7";
      ctx.fillText(`T${index + 1}`, x, textY);
    }
  }

  function render() {
    const [speed, direction, ...values] = active.rows[frame];
    const heading = values.slice(0, 3);
    const power = values.slice(3, 6);
    const energy = values.slice(6, 9);
    const travel = values.slice(9, 12);
    const time = frame * layout.step;
    const minutes = Math.floor(time / 60);
    const seconds = time % 60;
    slider.value = frame;
    slider.setAttribute("aria-valuetext", `${minutes} minutes, ${seconds} seconds`);
    byId("clock").textContent = `${minutes}:${String(seconds).padStart(2, "0")} / 45:00`;
    byId("inflow").textContent = `From ${numeric.format(direction)}° · ${numeric.format(speed)} m/s`;
    byId("energy").textContent = numeric.format(total(energy));
    byId("travel").textContent = numeric.format(total(travel));
    byId("power").textContent = (total(power) / 1000).toFixed(2);
    for (const [i, row] of cells.entries()) {
      row[0].textContent = signed.format(Number((heading[i] + direction - 270).toFixed(1)));
      row[1].textContent = (power[i] / 1000).toFixed(2);
      row[2].textContent = numeric.format(energy[i]);
    }
    draw();
  }

  wind.addEventListener("change", () => { setControllers(); load(); });
  controller.addEventListener("change", load);
  slider.addEventListener("input", () => {
    pause();
    frame = Number(slider.value);
    render();
  });
  play.addEventListener("click", () => {
    if (timer !== undefined) { pause(); return; }
    if (frame === Number(slider.max)) { frame = 0; render(); }
    play.innerHTML = '<span aria-hidden="true">Ⅱ</span> Pause';
    timer = window.setInterval(() => {
      frame += 1;
      render();
      if (frame === Number(slider.max)) pause();
    }, 240);
  });
  new ResizeObserver(draw).observe(canvas);
  readReplayJson("layout").then((meta) => {
    layout = meta;
    setControllers();
    load();
  }).catch(() => {
    status.hidden = false;
    status.textContent = localFiles
      ? "The replay files could not load. Keep this page beside its replay folder or use the hosted website."
      : "The layout could not load. Reload the page to try again.";
  });
})();
