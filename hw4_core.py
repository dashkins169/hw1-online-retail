from pathlib import Path
import os
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))


def find_excel():
    env_path = os.environ.get('ONLINE_RETAIL_XLSX')
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    for folder in [Path('/kaggle/input'), Path('data'), Path('.')]:
        if folder.exists():
            found = sorted(folder.rglob('Online Retail.xlsx'))
            if found:
                return found[0]
    raise FileNotFoundError('Подключите Online Retail.xlsx через Kaggle Add Input или поместите его в data/')


def prepare_panel(file_path):
    raw = pd.read_excel(file_path, dtype={'InvoiceNo': str, 'StockCode': str})
    codes = raw['StockCode'].str.upper().str.strip()
    ok = (raw['Quantity'] > 0) & (raw['UnitPrice'] > 0)
    ok &= ~raw['InvoiceNo'].str.startswith('C', na=False)
    ok &= codes.str.fullmatch(r'\d{5}[A-Z]?', na=False)
    data = raw.loc[ok, ['InvoiceDate', 'Quantity']].copy()
    data['StockCode'] = codes[ok]
    data['date'] = data['InvoiceDate'].dt.normalize()
    daily = data.groupby(['date', 'StockCode'])['Quantity'].sum().unstack('StockCode')
    calendar = pd.date_range('2010-12-01', '2011-12-09', freq='D')
    panel = daily.reindex(calendar).fillna(0).astype(np.float32)
    return panel, len(raw), len(data)


def choose_items(panel, cfg):
    train = panel.loc[:cfg['train_end']]
    activity = (train > 0).mean()
    eligible = ((train > 0).sum() >= cfg['min_active_train_days']) & (train.sum() >= cfg['min_train_units'])
    activity = activity[eligible]
    lower, upper = cfg['activity_thresholds']
    groups = pd.Series(np.where(activity < lower, 'Редкий', np.where(activity < upper, 'Средний', 'Частый')), index=activity.index)
    rng = np.random.default_rng(cfg['seed'])
    chosen = []
    for name in ['Редкий', 'Средний', 'Частый']:
        codes = np.array(sorted(groups.index[groups == name]))
        size = min(cfg['items_per_group'], len(codes))
        chosen.extend(rng.choice(codes, size=size, replace=False).tolist())
    if '22423' in groups.index and '22423' not in chosen:
        chosen.append('22423')
    chosen = sorted(chosen)
    return panel[chosen], groups.loc[chosen], activity.loc[chosen], int(eligible.sum())


def weekday_features(date_index):
    d = date_index.dayofweek.to_numpy()
    return np.column_stack((np.sin(2 * np.pi * d / 7), np.cos(2 * np.pi * d / 7))).astype(np.float32)


class WindowDataset(Dataset):
    def __init__(self, values, scale, dow, ends, context, horizon):
        self.values = values
        self.scale = scale
        self.dow = dow
        self.context = context
        self.horizon = horizon
        self.indices = [(i, t) for t in ends for i in range(len(values))]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i, t = self.indices[index]
        s = self.scale[i]
        return (
            torch.from_numpy(self.values[i, t - self.context:t] / s),
            torch.from_numpy(self.dow[t - self.context:t]),
            torch.from_numpy(self.dow[t:t + self.horizon]),
            torch.tensor(s, dtype=torch.float32),
            torch.from_numpy(self.values[i, t:t + self.horizon] / s)
        )


class GlobalQuantileGRU(nn.Module):
    def __init__(self, hidden_size, seasonal_skip=0.35):
        super().__init__()
        self.seasonal_skip = seasonal_skip
        self.gru = nn.GRU(input_size=4, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size + 5, 64), nn.ReLU(), nn.Linear(64, 3))
        self.softplus = nn.Softplus()

    def forward(self, past, past_dow, future_dow, scale):
        context = torch.clamp(past, min=0, max=30)
        x = torch.cat([torch.log1p(context).unsqueeze(-1), context.unsqueeze(-1), past_dow], dim=-1)
        _, h = self.gru(x)
        steps = future_dow.shape[1]
        seasonal = torch.log1p(context[:, -7:][:, torch.arange(steps, device=context.device) % 7])
        leads = torch.arange(1, steps + 1, device=context.device).float().view(1, steps, 1) / steps
        features = torch.cat([
            h[-1].unsqueeze(1).expand(-1, steps, -1),
            seasonal.unsqueeze(-1), future_dow,
            leads.expand(len(past), -1, -1),
            (torch.log1p(scale) / 10).view(-1, 1, 1).expand(-1, steps, -1)
        ], dim=-1)
        raw = self.head(features)
        q10 = torch.relu(raw[..., 0])
        q50 = q10 + self.seasonal_skip * context[:, -7:][:, torch.arange(steps, device=context.device) % 7] + self.softplus(raw[..., 1])
        q90 = q50 + self.softplus(raw[..., 2])
        return torch.stack([q10, q50, q90], dim=-1)


def pinball_loss(pred, actual):
    levels = pred.new_tensor([0.1, 0.5, 0.9]).view(1, 1, 3)
    diff = actual.unsqueeze(-1) - pred
    return torch.maximum(levels * diff, (levels - 1) * diff).mean()


def predict_gru(model, values, scales, dow, end, context, horizon, batch_size=512):
    model.eval()
    results = []
    with torch.no_grad():
        for indices in np.array_split(np.arange(len(values)), max(1, int(np.ceil(len(values) / batch_size)))):
            s = torch.from_numpy(scales[indices])
            x = torch.from_numpy(values[indices, end - context:end] / scales[indices, None])
            wd_past = torch.from_numpy(np.broadcast_to(dow[end - context:end], (len(indices), context, 2)).copy())
            wd_future = torch.from_numpy(np.broadcast_to(dow[end:end + horizon], (len(indices), horizon, 2)).copy())
            pred = model(x, wd_past, wd_future, s).numpy() * scales[indices, None, None]
            results.append(pred)
    return np.concatenate(results).astype(np.float32)


def fit_gru(values, scales, dow, train_ends, val_ends, cfg):
    train_ds = WindowDataset(values, scales, dow, train_ends, cfg['context'], cfg['horizon'])
    val_ds = WindowDataset(values, scales, dow, val_ends, cfg['context'], cfg['horizon'])
    train_dl = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=cfg['batch_size'] * 2, shuffle=False, num_workers=0)
    model = GlobalQuantileGRU(cfg['hidden_size'], cfg.get('seasonal_skip', 0.35))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    best_loss = float('inf')
    best_state = None
    bad_epochs = 0
    history = []
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        train_losses = []
        for past, past_dow, future_dow, scale, targets in train_dl:
            opt.zero_grad()
            preds = model(past, past_dow, future_dow, scale)
            loss = pinball_loss(preds, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_losses.append(float(loss.item()))
        model.eval()
        valid_losses = []
        with torch.no_grad():
            for past, past_dow, future_dow, scale, targets in val_dl:
                preds = model(past, past_dow, future_dow, scale)
                valid_losses.append((pinball_loss(preds, targets).item(), len(past)))
        val_loss = np.average([v for v, _ in valid_losses], weights=[n for _, n in valid_losses])
        history.append({'epoch': epoch, 'train_pinball_scaled': np.mean(train_losses), 'val_pinball_scaled': val_loss})
        print(f'Epoch {epoch:02d}: train={np.mean(train_losses):.4f}, validation={val_loss:.4f}')
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg['patience']:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def seasonal_naive_quantiles(values, end, weeks, horizon=14):
    historical = values[:, end - 7 * (weeks + 1):end]
    if historical.shape[1] != 7 * (weeks + 1):
        raise ValueError('Недостаточно истории для seasonal-naive')
    weekly = historical.reshape(len(values), weeks + 1, 7)
    residuals = weekly[:, 1:, :] - weekly[:, :-1, :]
    q = np.quantile(residuals, [0.1, 0.5, 0.9], axis=1).transpose(1, 2, 0)
    anchor = weekly[:, -1, :]
    p = np.maximum(0, anchor[:, np.arange(horizon) % 7, None] + q[:, np.arange(horizon) % 7, :])
    return p.astype(np.float32)


def make_predictions(values, codes, groups, dates, origins, horizon, name, predictor):
    result = []
    codes = np.asarray(codes)
    group_values = np.asarray(groups)
    for t in origins:
        forecast = predictor(t)
        truth = values[:, t:t + horizon]
        assert forecast.shape == (len(codes), horizon, 3)
        assert np.all(np.isfinite(forecast)) and np.all(forecast >= 0)
        assert np.all(np.diff(forecast, axis=2) >= -1e-5)
        result.append(pd.DataFrame({
            'model': name,
            'origin': np.repeat(dates[t].strftime('%Y-%m-%d'), len(codes) * horizon),
            'StockCode': np.repeat(codes, horizon),
            'group': np.repeat(group_values, horizon),
            'date': np.tile(dates[t:t + horizon].strftime('%Y-%m-%d'), len(codes)),
            'horizon_day': np.tile(np.arange(1, horizon + 1), len(codes)),
            'actual': truth.reshape(-1),
            'P10': forecast[:, :, 0].reshape(-1),
            'P50': forecast[:, :, 1].reshape(-1),
            'P90': forecast[:, :, 2].reshape(-1)
        }))
    return pd.concat(result, ignore_index=True)


def summary_metrics(frame, group_keys):
    def score(f):
        y = f['actual'].to_numpy()
        q = f[['P10', 'P50', 'P90']].to_numpy()
        d = y[:, None] - q
        pinball = np.maximum(d * [0.1, 0.5, 0.9], d * [-0.9, -0.5, -0.1]).mean(axis=0)
        return pd.Series({
            'MAE_P50': np.abs(y - q[:, 1]).mean(),
            'pinball_P10': pinball[0],
            'pinball_P50': pinball[1],
            'pinball_P90': pinball[2],
            'coverage': np.mean((y >= q[:, 0]) & (y <= q[:, 2])),
            'mean_width': np.mean(q[:, 2] - q[:, 0]),
            'N': len(f)
        })
    return frame.groupby(group_keys, sort=False).apply(score, include_groups=False).reset_index()
