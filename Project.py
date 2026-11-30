import math
from dataclasses import dataclass
from functools import lru_cache

# -----------------------------
# CARD DISTRIBUTION (p(x))
# -----------------------------
CARD_PROBS = {
    2: 1/13, 3: 1/13, 4: 1/13, 5: 1/13,
    6: 1/13, 7: 1/13, 8: 1/13, 9: 1/13,
    10: 4/13,  # 10, J, Q, K
    11: 1/13   # Ace
}

ACTIONS = ["hit", "stand", "double"]

# -----------------------------
# STATE (как possibilities)
# -----------------------------
@dataclass(frozen=True)
class State:
    player_total: int
    dealer_card: int
    usable_ace: bool


# -----------------------------
# ENTROPY (H(X))
# -----------------------------
def entropy(probs):
    return -sum(p * math.log2(p) for p in probs if p > 0)


# -----------------------------
# UPDATE HAND (как refresh)
# -----------------------------
def update_hand(total, usable_ace, card):
    if card == 11:
        total += 11
        if total <= 21:
            usable_ace = True
        else:
            total -= 10
    else:
        total += card

    if total > 21 and usable_ace:
        total -= 10
        usable_ace = False

    return total, usable_ace


# -----------------------------
# DEALER PLAY (dealer draws until 17)
# -----------------------------
@lru_cache(None)
def dealer_play(dealer_total, dealer_usable_ace):
    if dealer_total >= 17:
        if dealer_total > 21:
            return {22: 1.0}  # 22 means dealer bust
        return {dealer_total: 1.0}

    results = {}

    for card, prob in CARD_PROBS.items():
        new_total, new_ace = update_hand(
            dealer_total,
            dealer_usable_ace,
            card
        )

        sub_results = dealer_play(new_total, new_ace)

        for final_total, sub_prob in sub_results.items():
            results[final_total] = results.get(final_total, 0) + prob * sub_prob

    return results


# -----------------------------
# DEALER DISTRIBUTION FROM VISIBLE CARD
# -----------------------------
def dealer_final_distribution(dealer_card):
    results = {}

    # dealer has one hidden card
    for hidden_card, prob in CARD_PROBS.items():
        total = 0
        usable_ace = False

        total, usable_ace = update_hand(total, usable_ace, dealer_card)
        total, usable_ace = update_hand(total, usable_ace, hidden_card)

        sub_results = dealer_play(total, usable_ace)

        for final_total, sub_prob in sub_results.items():
            results[final_total] = results.get(final_total, 0) + prob * sub_prob

    return results


# -----------------------------
# REWARD FUNCTION R(s,a,x)
# -----------------------------
def reward(player, dealer):
    if player > 21:
        return -1
    if dealer == 22:
        return 1
    if player > dealer:
        return 1
    if player < dealer:
        return -1
    return 0


# -----------------------------
# DISTRIBUTION (как get_pattern_distributions)
# P(X)
# -----------------------------
def get_card_distribution():
    return CARD_PROBS


# -----------------------------
# EXPECTED REWARD E[R|s,a]
# -----------------------------
def expected_reward(state, action):

    if action == "stand":
        total = 0
        dealer_dist = dealer_final_distribution(state.dealer_card)

        for dealer_total, prob in dealer_dist.items():
            total += prob * reward(state.player_total, dealer_total)

        return total

    if action == "hit":
        total = 0

        for card, prob in CARD_PROBS.items():
            new_total, new_ace = update_hand(
                state.player_total,
                state.usable_ace,
                card
            )

            if new_total > 21:
                total += prob * (-1)
            else:
                total += prob * best_value(
                    State(new_total, state.dealer_card, new_ace)
                )

        return total

    if action == "double":
        total = 0

        for card, prob in CARD_PROBS.items():
            new_total, new_ace = update_hand(
                state.player_total,
                state.usable_ace,
                card
            )

            if new_total > 21:
                total += prob * (-2)
            else:
                dealer_dist = dealer_final_distribution(state.dealer_card)

                for dealer_total, dealer_prob in dealer_dist.items():
                    total += prob * dealer_prob * reward(new_total, dealer_total) * 2

        return total


# -----------------------------
# VALUE FUNCTION (как entropy scoring)
# -----------------------------
@lru_cache(None)
def best_value(state):
    values = [expected_reward(state, a) for a in ACTIONS]
    return max(values)


# -----------------------------
# POLICY (как next_guess_map)
# -----------------------------
strategy_map = {}

def best_action(state):
    values = {a: expected_reward(state, a) for a in ACTIONS}
    best = max(values, key=values.get)

    strategy_map[state] = best

    return best


# -----------------------------
# INFORMATION MEASURE
# I(X;A) ≈ H(before) - H(after)
# -----------------------------
def information_gain(state):
    before = entropy(list(CARD_PROBS.values()))

    after_probs = []
    for card, prob in CARD_PROBS.items():
        update_hand(
            state.player_total,
            state.usable_ace,
            card
        )
        after_probs.append(prob)

    after = entropy(after_probs)

    return before - after


# -----------------------------
# SIMULATION (как simulate_games)
# -----------------------------
def simulate():
    for usable_ace in [False, True]:
        for player in range(12, 22):
            for dealer in range(2, 12):

                state = State(player, dealer, usable_ace)

                action = best_action(state)
                info = information_gain(state)

                print(
                    f"State={state} -> Action={action}, InfoGain={round(info, 3)}"
                )


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    simulate()