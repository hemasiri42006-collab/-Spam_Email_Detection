
document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("analyzeForm");
    const emailInput = document.getElementById("emailInput");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const resultBox = document.getElementById("resultBox");
    const resultBadge = document.getElementById("resultBadge");
    const resultConfidence = document.getElementById("resultConfidence");
    const resultMeter = document.getElementById("resultMeter");
    const resultSummary = document.getElementById("resultSummary");
    const charCount = document.getElementById("charCount");
    const clearBtn = document.getElementById("clearBtn");
    const spamSampleBtn = document.getElementById("spamSampleBtn");
    const safeSampleBtn = document.getElementById("safeSampleBtn");

    if (!form || !emailInput || !analyzeBtn || !resultBox) {
        console.error("Required HTML elements are missing. Check index.html IDs.");
        return;
    }

    function updateCount() {
        if (charCount) {
            charCount.textContent = `${emailInput.value.length} characters`;
        }
    }

    emailInput.addEventListener("input", updateCount);

    function loadSample(message) {
        emailInput.value = message;
        updateCount();
        resultBox.classList.add("hidden");
        emailInput.focus();
    }

    if (spamSampleBtn) {
        spamSampleBtn.addEventListener("click", () => {
            loadSample(
                "Congratulations! You have won a FREE iPhone! Click here immediately to claim your prize. Limited offer! Claim your reward now!"
            );
        });
    }

    if (safeSampleBtn) {
        safeSampleBtn.addEventListener("click", () => {
            loadSample(
                "Hi John, our meeting is scheduled for tomorrow at 10 AM. Please review the project documents before attending. Thank you."
            );
        });
    }

    if (clearBtn) {
        clearBtn.addEventListener("click", () => {
            emailInput.value = "";
            updateCount();
            resultBox.classList.add("hidden");
            emailInput.focus();
        });
    }

    form.addEventListener("submit", async (event) => {
        event.preventDefault();

        const email = emailInput.value.trim();

        if (!email) {
            alert("Please enter an email message.");
            emailInput.focus();
            return;
        }

        analyzeBtn.disabled = true;
        analyzeBtn.classList.add("loading");

        const label = analyzeBtn.querySelector(".btn-label");
        if (label) label.textContent = "Analyzing Email...";

        resultBox.classList.add("hidden");

        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ email: email })
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || "Prediction request failed.");
            }

            displayResult(data);

        } catch (error) {
            console.error("Prediction error:", error);

            resultBox.classList.remove("hidden");
            resultBadge.textContent = "ERROR";
            resultBadge.className = "result-badge error";
            resultConfidence.textContent = "Analysis failed";
            resultMeter.style.width = "0%";
            resultSummary.textContent = error.message;

        } finally {
            analyzeBtn.disabled = false;
            analyzeBtn.classList.remove("loading");

            if (label) label.textContent = "✦ Analyze Email →";
        }
    });

    function displayResult(data) {
        const prediction = String(data.prediction || "").toLowerCase().trim();

        let isSpam;

        if (prediction === "spam") {
            isSpam = true;
        } else if (
            prediction === "ham" ||
            prediction === "safe" ||
            prediction === "not spam"
        ) {
            isSpam = false;
        } else {
            throw new Error("The model returned an unknown prediction: " + prediction);
        }

        let spam = Number(data.spam_probability);
        let ham = Number(data.ham_probability);

        if (!Number.isFinite(spam) || !Number.isFinite(ham)) {
            throw new Error("Invalid probability values received from model.");
        }

        if (spam <= 1 && ham <= 1) {
            spam *= 100;
            ham *= 100;
        }

        spam = Math.max(0, Math.min(100, spam));
        ham = Math.max(0, Math.min(100, ham));

        const confidence = isSpam ? spam : ham;

        resultBox.classList.remove("hidden");

        resultBadge.textContent = isSpam
            ? "⚠ SPAM DETECTED"
            : "✓ SAFE EMAIL";

        resultBadge.className = isSpam
            ? "result-badge spam"
            : "result-badge safe";

        resultConfidence.textContent =
            `Confidence: ${confidence.toFixed(2)}%`;

        resultMeter.style.width = `${confidence}%`;

        resultMeter.className = isSpam
            ? "meter-fill spam"
            : "meter-fill safe";

        resultSummary.textContent = isSpam
            ? "This message has been classified as SPAM. Avoid suspicious links and requests for personal information."
            : "This message has been classified as SAFE by the machine learning model.";

        resultBox.scrollIntoView({
            behavior: "smooth",
            block: "nearest"
        });
    }

    updateCount();
});
