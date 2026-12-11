**Title**: Caching for `require_decoding`

The hook is a method on `Features`:

```python
def set_custom_decoding_criteria(self, custom_criteria: Optional[callable] = None): ...
```
Passing `None` restores the default behaviour. The criteria set this way participate in the caching described below.

`custom_criteria` is called with a column's feature object as given (for example the `Sequence` itself, not its inner feature) and returns a bool, which is used for that column in place of the default rule. `set_custom_decoding_criteria` recomputes `_column_requires_decoding` for every column at once.


**Pull Request Details**

**Description**:
This PR introduces a caching mechanism in the `require_decoding` function to improve performance by avoiding redundant recalculations of decoding requirements. The caching mechanism stores results of decoding checks for each feature and reuses them for subsequent checks. This enhancement may impact the synchronization behavior in the `keep_features_dicts_synced` decorator, and adjustments have been made to accommodate this.

**Technical Background**:
**Problem**:
The `require_decoding` function recalculates decoding requirements each time it is called, which can result in unnecessary performance overhead, especially when called multiple times for the same features.

**Solution**:
A caching mechanism is introduced to store the results of decoding checks for features. This improves performance by reducing redundant calculations. Changes are also made to ensure compatibility with the `keep_features_dicts_synced` decorator.

**Files Modified**
- `src/datasets/features/features.py`