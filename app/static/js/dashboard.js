// The skyline readout, the chart tabs and the notice.
{
    const notice = document.getElementById('notice');
    document.getElementById('notice-close').addEventListener('click', () => {
        notice.hidden = true;
        try { localStorage.setItem('bannerDismissed_v2', Date.now()); } catch (e) { /* storage blocked */ }
    });
}

{
    const bars = document.getElementById('bars');
    const readout = document.getElementById('readout');
    if (bars) {
        const coins = [...bars.querySelectorAll('[data-name]')];
        const hint = readout.textContent;
        let current = null;

        const show = (coin) => {
            if (coin === current) return;
            if (current) current.classList.remove('active');
            current = coin;
            if (!coin) { readout.textContent = hint; return; }
            coin.classList.add('active');
            const name = document.createElement('strong');
            name.textContent = coin.dataset.name;
            readout.replaceChildren(name, ` ${coin.dataset.btc} against Bitcoin, ${coin.dataset.usd} in dollars`);
        };
        const follow = (event) => {
            const box = bars.getBoundingClientRect();
            const index = Math.floor((event.clientX - box.left) / box.width * coins.length);
            show(coins[Math.min(Math.max(index, 0), coins.length - 1)]);
        };
        bars.addEventListener('pointermove', follow);
        bars.addEventListener('pointerdown', follow);
        // A finger lifting also fires pointerleave: keep the last coin on screen for touch.
        bars.addEventListener('pointerleave', (event) => { if (event.pointerType === 'mouse') show(null); });
    }
}

{
    const tabs = [...document.querySelectorAll('[role=tab]')];
    const panel = document.getElementById('chart');
    const dark = window.matchMedia('(prefers-color-scheme: dark)');
    let selected = tabs[0];
    let visible = false;

    const draw = () => {
        if (!visible || !window.TradingView) return;
        new TradingView.widget({
            container_id: 'chart-widget',
            symbol: selected.dataset.symbol,
            width: '100%',
            height: '100%',
            interval: 'D',
            timezone: 'Etc/UTC',
            theme: dark.matches ? 'dark' : 'light',
            style: '1',
            locale: 'en',
            enable_publishing: false,
            allow_symbol_change: false,
            hide_top_toolbar: true,
            hide_side_toolbar: true,
            hide_legend: true,
            hide_volume: true,
            save_image: false,
        });
    };

    const select = (tab) => {
        selected = tab;
        for (const t of tabs) {
            t.setAttribute('aria-selected', t === tab);
            t.tabIndex = t === tab ? 0 : -1;
        }
        panel.setAttribute('aria-labelledby', tab.id);
        draw();
    };

    for (const tab of tabs) {
        tab.addEventListener('click', () => select(tab));
        tab.addEventListener('keydown', (event) => {
            const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
            if (!step) return;
            const next = tabs[(tabs.indexOf(tab) + step + tabs.length) % tabs.length];
            next.focus();
            select(next);
        });
    }
    dark.addEventListener('change', draw);

    // Load the chart when the reader gets near it; tv.js may arrive before or after that.
    const library = document.querySelector('script[src*="tradingview"]');
    library.addEventListener('load', draw);
    const observer = new IntersectionObserver((entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return;
        observer.disconnect();
        visible = true;
        draw();
    }, { rootMargin: '400px' });
    observer.observe(panel);
}
