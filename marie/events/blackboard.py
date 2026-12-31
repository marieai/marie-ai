"""Private CloudEvent matching. Only Studio can turn a receipt into a session."""

from marie.events.pattern import Pattern, compile_pattern


def _subscriptions(participant: dict) -> list[Pattern]:
    patterns = []
    facts = participant['facts']
    if facts:
        pattern: dict = {'type': ['marie.blackboard.fact']}
        if facts != '*':
            pattern['data'] = {'key': facts}
        patterns.append(compile_pattern(pattern))
    if participant['notes']:
        patterns.append(compile_pattern({'type': ['marie.blackboard.note']}))
    return patterns


def recipients(case: dict) -> dict[str, list[str]]:
    """Record even empty recipient lists so the last post can close the case."""
    subscriptions = {
        'participant:' + p['id']: _subscriptions(p) for p in case['participants']
    }
    result = {}
    for post in case['posts']:
        if post['author'] == 'operator':
            continue
        event = post['event']
        if (
            post['author'] not in subscriptions
            or post['sequence'] != post['position']
            or post['kind'] not in ('fact', 'note')
            or event['specversion'] != '1.0'
            or event['source'] != 'urn:marie:blackboard:' + case['id']
            or event['id'] != post['id']
            or event['type'] != 'marie.blackboard.' + post['kind']
            or event['data'] != ({'key': post['key']} if post['kind'] == 'fact' else {})
        ):
            raise ValueError('Invalid private board event')
        result[post['id']] = [
            role
            for role, patterns in subscriptions.items()
            if role != post['author'] and any(test(event) for test in patterns)
        ]
    return result
