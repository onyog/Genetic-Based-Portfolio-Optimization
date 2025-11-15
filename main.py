import yfinance as yf
import pandas as pd
import numpy as np
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


tickers = ["SHY", "IEF", "TLT", "LQD", "BND", "XLU", "XLP", "VNQ", "GLD"]


def FetchData(tickers):
    d = yf.download(tickers, start="2013-01-01")

    # Using a buy-and-hold strategy from the beginning to the end of the period
    for t in tickers:
        d["Percentage Change", t] = d["Close", t].pct_change()

    d.to_csv(f"Data.csv")
    return d


def Performance(allocations, returns):
    weights = np.array(allocations) # Convert allocations to numpy array
    meanReturns = returns.mean() # Find the mean of the returns
    covarienceMatrix = returns.cov() #

    finalReturn = np.sum(meanReturns * weights) * 252  # Annualized return
    volatility = np.sqrt(np.dot(weights.T, np.dot(covarienceMatrix * 252, weights))) # calculate the volatility with the allocation
    sharpeRatio = finalReturn / volatility
    return finalReturn, volatility, sharpeRatio


def RandomAllocation(length, alpha=1.0):
    # set a full list of random allocations so they all add up to 1
    return np.random.dirichlet(np.ones(length) * alpha)

def Mutate(allocation):
    # Add a small random noise
    noise = np.random.normal(0, 0.02, len(allocation))
    allocation = allocation + noise
    # Ensure no negatives and normalize
    allocation = np.clip(allocation, 0, None)
    allocation = allocation / np.sum(allocation)
    return allocation


if "__main__" == __name__:

    data = FetchData(tickers)
    allocation = RandomAllocation(len(tickers))

    returnsDf = pd.DataFrame()
    for t in tickers:
        returnsDf[t] = data["Percentage Change", t]

    creatureCount = 100
    topCount = int(creatureCount * 0.25) # The number of allocations that will be passed on

    trainingAllocations = [RandomAllocation(len(tickers)) for i in range(creatureCount)]

    iterations = 100

    bestAllocations = []
    topResults = []

    for i in tqdm(range(iterations)):
        trainingResults = [Performance(a, returnsDf) for a in trainingAllocations]

        returns = [r[0] for r in trainingResults]
        volList = [r[1] for r in trainingResults]

        returnsBounds = np.percentile(returns, 75)
        volatilityBounds = np.percentile(volList, 25)

        resultsAllocationPair = list(zip(trainingAllocations, trainingResults))

        # Making sure only the ideal consitions of volatility and returns will be passed on
        filteredResultsAllocationPair = [p for p in resultsAllocationPair if p[1][0] >= returnsBounds and p[1][1] <= volatilityBounds]


        if len(filteredResultsAllocationPair) < topCount:
            filteredResultsAllocationPair = resultsAllocationPair

        # Sort by fitness (highest Sharpe first)
        #print(f"TOP RETURNS {max(trainingResults)}")
        t = sorted(trainingResults, key=lambda x: x[2], reverse=True)[0]
        topResults.append(t)

        sortedPairs = sorted(filteredResultsAllocationPair, key=lambda x: x[1][2], reverse=True)
        bestAllocation = sortedPairs[0][0] # The very best allocation this iteration
        bestAllocations.append(bestAllocation)

        parents = [x[0] for x in sortedPairs[:topCount]]  # top portfolios

        newChildren = []
        for j in range(creatureCount - topCount):
            newChildren.append(Mutate(random.choice(parents)))
        trainingAllocations = parents + newChildren


    fig, axs = plt.subplots(3, figsize=(6, 6))

    vals = list(zip(*topResults))

    axs[0].plot(vals[0], color='blue')
    axs[0].set_title('Final Returns')

    axs[1].plot(vals[1], color='yellow')
    axs[1].set_title('Volatility')

    axs[2].plot(vals[2], color='red')
    axs[2].set_title('Sharpe Ratio')

    fig.savefig("Stats.png")
    plt.show()

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(tickers, bestAllocations[0])
    ax.set_ylim(0, 1)
    plt.xticks(rotation=90)
    ax.set_ylabel("Allocation Weight")
    ax.set_title("Evolution of Portfolio Allocation")

    def update(frame):
        weights = bestAllocations[frame]
        for bar, w in zip(bars, weights):
            bar.set_height(w)
        ax.set_title(f"Generation {frame + 1}")
        return bars


    ani = FuncAnimation(fig, update, frames=len(bestAllocations), interval=150, blit=False)
    plt.show()
    ani.save("Portfolio Evolution.gif", writer="pillow", fps=10)

