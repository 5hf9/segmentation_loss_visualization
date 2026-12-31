/** Thrown by a loss that nobody has written yet. The page and the tests both look for it. */
export class NotBuilt extends Error {
  constructor(name) {
    super(`${name} is not built yet`);
    this.name = "NotBuilt";
  }
}
