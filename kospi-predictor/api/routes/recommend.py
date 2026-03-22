from fastapi import APIRouter
from recommender.collaborative_filter import CollaborativeFilter
from recommender.portfolio_optimiser import PortfolioOptimiser

router = APIRouter()
cf = CollaborativeFilter()
optimiser = PortfolioOptimiser()

@router.get('/recommend/portfolio')
async def recommend_portfolio(user_id: str, risk: str = 'balanced'):
    # Mock fetching candidates with UP signals > 0.65 confidence
    candidates = ['005930', '000660', '035420', '035720', '051910', '068270']
    
    scored = cf.score_candidates(user_id, candidates)
    portfolio = optimiser.optimise(scored, risk_profile=risk)
    
    return {'user_id': user_id, 'risk_profile': risk, 'allocation': portfolio}
