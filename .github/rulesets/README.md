# Rulesets

`main.json` is the source of truth for the `protect-main` ruleset on GitHub.
It requires a squash-merged PR with the `checks` (ci.yml) and `commits` (commits.yml) jobs green,
and blocks force pushes and deletion of `main`. Nobody bypasses it, including the owner.

Approvals are 0 because the owner is the only maintainer and cannot approve their own PR;
the owner's approval is given in the PR conversation before the agent merges.

`integration_id` 15368 is the GitHub Actions app, so only Actions can satisfy the checks.

Apply after editing:

```bash
id=$(gh api repos/urielsv/ChordP/rulesets --jq '.[] | select(.name=="protect-main") | .id')
if [ -n "$id" ]; then
  gh api -X PUT "repos/urielsv/ChordP/rulesets/$id" --input .github/rulesets/main.json
else
  gh api -X POST repos/urielsv/ChordP/rulesets --input .github/rulesets/main.json
fi
```
