document.addEventListener('DOMContentLoaded', () => {
    const messageInput = document.getElementById('messageInput');
    const charCount = document.getElementById('charCount');
    const analyzeBtn = document.getElementById('analyzeBtn');
    
    const idleState = document.getElementById('idleState');
    const loadingState = document.getElementById('loadingState');
    const resultData = document.getElementById('resultData');
    
    // Character count
    messageInput.addEventListener('input', () => {
        const count = messageInput.value.length;
        charCount.textContent = count;
        
        if (count > 0) {
            analyzeBtn.disabled = false;
        } else {
            analyzeBtn.disabled = true;
        }
    });
    
    // Initial state
    analyzeBtn.disabled = true;
    
    // Analyze button click
    analyzeBtn.addEventListener('click', async () => {
        const text = messageInput.value.trim();
        if (!text) return;
        
        // Show loading state
        idleState.classList.add('hidden');
        resultData.classList.add('hidden');
        loadingState.classList.remove('hidden');
        analyzeBtn.disabled = true;
        
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ message: text })
            });
            
            const data = await response.json();
            
            if (data.error) {
                alert(data.error);
                loadingState.classList.add('hidden');
                idleState.classList.remove('hidden');
                analyzeBtn.disabled = false;
                return;
            }
            
            // Update UI with results
            updateResults(data);
            
            // Show results
            loadingState.classList.add('hidden');
            resultData.classList.remove('hidden');
            
        } catch (error) {
            console.error('Error analyzing message:', error);
            alert('Failed to connect to the analysis engine.');
            loadingState.classList.add('hidden');
            idleState.classList.remove('hidden');
        } finally {
            analyzeBtn.disabled = false;
        }
    });
    
    function updateResults(data) {
        // Classification Badge
        const badge = document.getElementById('classificationBadge');
        const icon = document.getElementById('classificationIcon');
        const text = document.getElementById('classificationText');
        
        if (data.is_spam) {
            badge.className = 'classification-badge spam';
            icon.className = 'fa-solid fa-triangle-exclamation';
            text.textContent = 'Spam Detected';
        } else {
            badge.className = 'classification-badge ham';
            icon.className = 'fa-solid fa-shield-check';
            text.textContent = 'Legitimate (Ham)';
        }
        
        // Confidence Score
        const confidencePct = (data.confidence * 100).toFixed(1);
        document.getElementById('confidenceValue').textContent = `${confidencePct}%`;
        
        // Set meter width
        setTimeout(() => {
            document.getElementById('confidenceFill').style.width = `${confidencePct}%`;
        }, 100);
        
        // Model Contributions
        updateModelCard('lr', data.details.lr_prob, data.contributions.LR);
        updateModelCard('mlp', data.details.mlp_prob, data.contributions.MLP);
        updateModelCard('nb', data.details.nb_prob, data.contributions.NB);
    }
    
    function updateModelCard(prefix, prob, weight) {
        const probPct = (prob * 100).toFixed(1);
        document.getElementById(`${prefix}Stat`).textContent = `${probPct}% Spam`;
        document.getElementById(`${prefix}Weight`).textContent = weight.toFixed(3);
        
        setTimeout(() => {
            document.getElementById(`${prefix}Bar`).style.width = `${probPct}%`;
            
            // Change bar color based on spam probability
            if (prob > 0.5) {
                document.getElementById(`${prefix}Bar`).style.backgroundColor = 'var(--spam-color)';
            } else {
                document.getElementById(`${prefix}Bar`).style.backgroundColor = 'var(--ham-color)';
            }
        }, 100);
    }
});
