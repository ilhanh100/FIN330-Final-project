import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
st.set_page_config(page_title='FIN 330 Financial Dashboard',layout='wide')
st.title('Stock Trend Analysis and Portfolio Performance')
@st.cache_data(ttl=3600)
def prices(tickers, period):
    return yf.download(tickers,period=period,auto_adjust=False,progress=False)['Close']
stock, portfolio = st.tabs(['Individual Stock Analysis','Portfolio Dashboard'])
with stock:
    ticker=st.text_input('Stock ticker','AAPL').strip().upper()
    try:
        p=prices([ticker],'6mo').squeeze().dropna()
        d=pd.DataFrame({'Close':p,'MA20':p.rolling(20).mean(),'MA50':p.rolling(50).mean()})
        delta=p.diff(); gain=delta.clip(lower=0).rolling(14).mean(); loss=(-delta.clip(upper=0)).rolling(14).mean()
        d['RSI']=100-100/(1+gain/loss); d.loc[(gain==0)&(loss==0),'RSI']=50
        d['Volatility']=p.pct_change().rolling(20).std()*np.sqrt(252)
        if len(d)<51: raise ValueError('Insufficient price history')
        c,a,b,r,v=d.iloc[-1]
        trend='Strong Uptrend' if c>a>b else 'Strong Downtrend' if c<a<b else 'Mixed Trend'
        momentum='Overbought' if r>70 else 'Oversold' if r<30 else 'Neutral'
        risk='High' if v>.40 else 'Medium' if v>.25 else 'Low'
        signal='Buy' if trend=='Strong Uptrend' and momentum!='Overbought' and risk!='High' else 'Sell' if trend=='Strong Downtrend' and momentum!='Oversold' else 'Hold'
        for col,(label,value) in zip(st.columns(5), [('Close',f'${c:.2f}'),('MA20',f'${a:.2f}'),('MA50',f'${b:.2f}'),('RSI',f'{r:.2f}'),('Volatility',f'{v:.2%}')]): col.metric(label,value)
        st.line_chart(d[['Close','MA20','MA50']]); st.line_chart(d[['RSI']]); st.line_chart(d[['Volatility']])
        st.write(f'{trend}; RSI: {momentum}; volatility risk: {risk}. Educational signal: **{signal}**. Buy requires an uptrend without overbought momentum or high risk; Sell requires a downtrend without oversold momentum; otherwise Hold.')
        st.dataframe(d.tail(20))
    except Exception as e: st.error(f'Unable to analyze stock: {e}')
with portfolio:
    names=st.text_input('Five distinct tickers','AAPL,MSFT,GOOGL,AMZN,JPM').upper().replace(' ','').split(',')
    weights=[st.number_input(f'Weight {i+1} (%)',0.,100.,20.,key=f'w{i}') for i in range(5)]
    benchmark=st.text_input('Benchmark','SPY').strip().upper()
    rf=st.number_input('Annual risk-free rate (%)',value=0.0)/100
    if len(names)!=5 or len(set(names))!=5 or benchmark in names or not np.isclose(sum(weights),100): st.warning('Enter five distinct stocks, a separate benchmark and weights totaling 100%.')
    else:
        try:
            p=prices(names+[benchmark],'1y')[names+[benchmark]].dropna()
            r=p.pct_change().dropna(); r['Portfolio']=r[names]@ (np.array(weights)/100)
            if len(r)<2: raise ValueError('Insufficient common price history')
            growth=(1+r).cumprod(); total=growth.iloc[-1]-1; vol=r.std()*np.sqrt(252); sharpe=(r.mean()*252-rf)/vol.replace(0,np.nan)
            summary=pd.DataFrame({'Total return':total,'Annualized volatility':vol,'Sharpe ratio':sharpe})
            st.dataframe(summary.style.format({'Total return':'{:.2%}','Annualized volatility':'{:.2%}','Sharpe ratio':'{:.2f}'}))
            st.line_chart(growth[['Portfolio',benchmark]]); st.line_chart(growth[names]); st.dataframe(r)
            diff=total['Portfolio']-total[benchmark]
            st.write(f'Portfolio relative return: {diff*100:+.2f} percentage points. It {"outperformed" if diff>0 else "underperformed" if diff<0 else "matched"} the benchmark and had {"higher" if vol.Portfolio>vol[benchmark] else "lower" if vol.Portfolio<vol[benchmark] else "equal"} volatility. Its Sharpe ratio was {sharpe.Portfolio:.2f} versus {sharpe[benchmark]:.2f} for the benchmark; higher Sharpe indicates better historical risk-adjusted return.')
            st.caption('Assumes daily rebalancing, closing prices, 252 trading days, no transaction costs or dividends. Historical results are not forecasts.')
        except Exception as e: st.error(f'Unable to analyze portfolio: {e}')
