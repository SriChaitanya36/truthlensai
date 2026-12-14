
const newsText = document.getElementById("news-text");
const analyzeButton = document.getElementById("analyze-button");
const sampleButton = document.getElementById("sample-button");
const clearButton = document.getElementById("clear-button");

const results = document.getElementById("results");
const message = document.getElementById("message");

let requestVersion = 0;

// Update word and character counts
function updateCounts() {
    const text = newsText.value.trim();

    const words = text
        ? text.split(/\s+/).length
        : 0;

    document.getElementById("word-count").textContent =
        `${words} words`;

    document.getElementById("char-count").textContent =
        `${newsText.value.length} / 20000 characters`;
}

// Display status messages
function showMessage(text, type = "") {
    message.textContent = text;
    message.className = type;
}

// Reset previous results
function resetResults() {
    requestVersion++;
    results.hidden = true;
    showMessage("");
    analyzeButton.disabled = false;
    analyzeButton.textContent = "Analyze News";
}

// Input event
newsText.addEventListener("input", () => {
    updateCounts();
    resetResults();
});

// Load illustrative sample
sampleButton.addEventListener("click", () => {
    newsText.value =
        "The government announced a new education initiative " +
        "on Monday aimed at improving digital learning facilities " +
        "in public schools. Officials said the proposed program " +
        "would provide additional training for teachers and " +
        "expand access to educational resources for students.";

    updateCounts();
    resetResults();

    showMessage(
        "Illustrative sample loaded successfully.",
        "success"
    );
});

// Clear input
clearButton.addEventListener("click", () => {
    newsText.value = "";

    updateCounts();
    resetResults();

    newsText.focus();
});

// Analyze news
analyzeButton.addEventListener("click", async () => {

    const text = newsText.value.trim();

    if (!text || text.split(/\s+/).length < 10) {
        showMessage(
            "Please enter at least 10 words.",
            "error"
        );
        return;
    }

    const currentRequest = ++requestVersion;

    analyzeButton.disabled = true;
    analyzeButton.textContent = "Analyzing...";

    results.hidden = true;

    showMessage("Analyzing news using the ML model...");

    try {
        const response = await fetch("/api/predict", {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({ text: text })
        });

        const data = await response.json();

        if (currentRequest !== requestVersion) {
            return;
        }

        if (!response.ok) {
            throw new Error(
                data.error || "Analysis failed"
            );
        }

        // Prediction badge
        const badge = document.getElementById(
            "prediction-badge"
        );

        badge.textContent = data.prediction;

        badge.className =
            data.prediction === "Likely Fake"
                ? "fake"
                : "real";

        // Confidence score
        document.getElementById(
            "confidence"
        ).textContent =
            `${data.confidence.toFixed(2)}%`;

        // Explanation
        document.getElementById(
            "explanation"
        ).textContent = data.explanation;

        // Fake probability
        document.getElementById(
            "fake-value"
        ).textContent =
            `${data.fake_probability.toFixed(2)}%`;

        // Real probability
        document.getElementById(
            "real-value"
        ).textContent =
            `${data.real_probability.toFixed(2)}%`;

        // Disclaimer
        document.getElementById(
            "disclaimer"
        ).textContent = data.disclaimer;

        // Display results
        results.hidden = false;

        document.getElementById(
            "fake-bar"
        ).style.width =
            `${data.fake_probability}%`;

        document.getElementById(
            "real-bar"
        ).style.width =
            `${data.real_probability}%`;

        showMessage(
            "Analysis completed successfully!",
            "success"
        );

        results.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    } catch (error) {

        if (currentRequest === requestVersion) {
            showMessage(
                error.message || "Unable to connect to server.",
                "error"
            );
        }

    } finally {

        if (currentRequest === requestVersion) {
            analyzeButton.disabled = false;
            analyzeButton.textContent = "Analyze News";
        }
    }
});

updateCounts();
